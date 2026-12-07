"""Scripted multi-turn conversations through the whole pipeline, every model and API mocked.

The real stages run (language rules, normalization, dialogue state, router, handlers, generation
payload); fastText, the scope gate, model A, model B, OpenWeatherMap and ExchangeRate-API are
offline fakes (tests/fakes.py). Reference date: 2026-12-01.
"""

from __future__ import annotations

from collections.abc import Sequence

import openai
import pytest

from tests.fakes import FakeLLM, FakeServices, make_pipeline, parsed, req, stage
from travel_agent.core.llm_client import Message
from travel_agent.core.schemas import HandlerResult
from travel_agent.gate.refusals import get_refusals
from travel_agent.handlers.base import HandlerContext, result
from travel_agent.normalization.normalize import NormalizedRequest
from travel_agent.pipeline.templates import get_templates

OWM = "api.openweathermap.org"
ER = "v6.exchangerate-api.com"


def statuses(payload: dict) -> list[tuple[str, str]]:
    return [(r["subcategory"], r["status"]) for r in payload["results"]]


# 1 ------------------------------------------------------------------------------------------


async def test_multi_request_message_runs_every_handler() -> None:
    text = "Flight from Paris to Lisbon on December 10 for 2, a hotel there until December 15, and the weather in Lisbon"  # noqa: E501
    h = make_pipeline(
        {
            text: [
                parsed(
                    req(
                        "flight_search",
                        origin="Paris",
                        destination="Lisbon",
                        date_start="December 10",
                        travelers=2,
                    ),
                    req(
                        "hotel_search",
                        destination="Lisbon",
                        date_start="December 10",
                        date_end="December 15",
                        travelers=2,
                    ),
                    req("weather", destination="Lisbon"),
                )
            ]
        }
    )
    response = await h.turn(text)

    assert response.answer == "[generation answer]"
    assert [s.status for s in response.trace] == ["ok"] * 8
    payload = h.llm.payload()
    assert payload["reply_language"] == "en"
    assert statuses(payload) == [("flight_search", "ok"), ("hotel_search", "ok"), ("weather", "ok")]
    flight, hotel, weather = (r["data"] for r in payload["results"])
    assert len(flight["outbound"]) == 3 and flight["travelers"] == 2
    assert flight["outbound"][0]["date"] == "2026-12-10"
    assert hotel["nights"] == 5 and hotel["rooms"] == 1 and len(hotel["hotels"]) == 3
    assert weather["current"]["temperature_c"] == 17.4
    assert len(h.services.calls_to(OWM)) == 1


# 2 ------------------------------------------------------------------------------------------


async def test_follow_up_reuses_previous_destination() -> None:
    first = "I need a hotel in Rome from December 3 to December 5"
    second = "and what's the weather there tomorrow?"
    h = make_pipeline(
        {
            first: [
                parsed(
                    req(
                        "hotel_search",
                        destination="Rome",
                        date_start="December 3",
                        date_end="December 5",
                    )
                )
            ],
            second: [parsed(req("weather", date_start="tomorrow"))],
        }
    )
    await h.turn(first)
    response = await h.turn(second)

    assert stage(response, "dialogue_state").details["carried_over"] == {"0": ["destination"]}
    weather = h.llm.payload()["results"][0]
    assert weather["status"] == "ok"
    assert weather["data"]["city"]["name"]["en"] == "Rome"
    assert weather["data"]["date"] == "2026-12-02"
    call = h.services.calls_to(OWM)[-1]
    assert call.url.path.endswith("/forecast")
    assert call.url.params["lat"].startswith("41.9")


# 3 ------------------------------------------------------------------------------------------


async def test_missing_slot_asks_then_completes_with_the_reply() -> None:
    first = "Je veux un vol pour Lisbonne"
    second = "depuis Paris le 12 décembre"
    combined = f"{first}\n{second}"
    h = make_pipeline(
        {
            first: [parsed(req("flight_search", destination="Lisbonne"))],
            combined: [
                parsed(
                    req(
                        "flight_search",
                        origin="Paris",
                        destination="Lisbonne",
                        date_start="12 décembre",
                    )
                )
            ],
        }
    )
    ask = await h.turn(first)

    expected = get_templates().question("fr", [("flight_search", ["origin", "date_start"])])
    assert ask.answer == expected
    assert "la ville de départ" in ask.answer and "la date de départ" in ask.answer
    assert stage(ask, "dialogue_state").status == "stop"
    assert h.llm.calls == []  # template, no model B call

    done = await h.turn(second)
    assert h.gate.seen[-1] == combined  # model A and the gate read pending text + reply
    assert h.understander.calls[-1][0] == combined
    result = h.llm.payload()["results"][0]
    assert result["status"] == "ok"
    assert result["data"]["outbound"][0]["date"] == "2026-12-12"
    assert h.llm.payload()["reply_language"] == "fr"
    assert stage(done, "dialogue_state").details.get("pending_clarification") is None


# 4 ------------------------------------------------------------------------------------------


async def test_off_topic_gets_the_refusal_template() -> None:
    h = make_pipeline({}, rejected_words=["recipe"])
    response = await h.turn("Can you give me a good pizza recipe?")

    assert response.answer == get_refusals().off_topic_reply("en")
    assert [s.stage for s in response.trace] == ["language_id", "scope_gate"]
    assert stage(response, "scope_gate").status == "stop"
    assert h.understander.calls == [] and h.llm.calls == []


# 5 ------------------------------------------------------------------------------------------


async def test_unsupported_language_answers_in_english_with_a_notice() -> None:
    text = "Quiero saber el tiempo en Madrid"
    h = make_pipeline(
        {text: [parsed(req("weather", destination="Madrid"))]},
        lang_overrides={text: [("es", 0.97), ("pt", 0.01)]},
    )
    response = await h.turn(text)

    notice = get_refusals().unsupported_language
    assert response.answer == f"{notice}\n\n[generation answer]"
    details = stage(response, "language_id").details
    assert details["supported"] is False and details["detected"] == "es"
    assert h.llm.payload()["reply_language"] == "en"


# 6 ------------------------------------------------------------------------------------------


async def test_out_of_catalog_city_is_unsupported() -> None:
    text = "What's the weather in Oslo?"
    h = make_pipeline({text: [parsed(req("weather", destination="Oslo"))]})
    response = await h.turn(text)

    result = h.llm.payload()["results"][0]
    assert result["status"] == "unsupported"
    assert result["data"] == {"places_not_covered": {"destination": "Oslo"}}
    assert h.services.calls_to(OWM) == []
    assert stage(response, "dialogue_state").details["missing_slots"] == {}


# 7 ------------------------------------------------------------------------------------------


async def test_handler_error_is_reported_and_other_requests_still_answered() -> None:
    text = "Convert 100 euros to dinars, and how many bags can I take?"
    h = make_pipeline(
        {
            text: [
                parsed(
                    req(
                        "currency_exchange", currency_from="euros", currency_to="dinars", amount=100
                    ),
                    req("flight_baggage"),
                )
            ]
        },
        services=FakeServices(fail={"exchangerate": [500, 503]}),
    )
    response = await h.turn(text)

    payload = h.llm.payload()
    assert statuses(payload) == [("currency_exchange", "error"), ("flight_baggage", "ok")]
    assert len(h.services.calls_to(ER)) == 2  # first try + 1 retry
    assert "Demo Air" in payload["results"][1]["data"]["document"]
    assert response.answer == "[generation answer]"


# 8 ------------------------------------------------------------------------------------------


async def test_weather_beyond_the_forecast_range_is_unavailable() -> None:
    text = "What will the weather be in Paris on December 20?"
    h = make_pipeline(
        {text: [parsed(req("weather", destination="Paris", date_start="December 20"))]}
    )
    await h.turn(text)

    result = h.llm.payload()["results"][0]
    assert result["status"] == "unavailable"
    assert result["data"]["reason"] == "beyond_forecast_range"
    assert result["data"]["forecast_available_until"] == "2026-12-06"
    assert h.services.calls_to(OWM) == []  # never invents a forecast


# 9 ------------------------------------------------------------------------------------------


async def test_near_miss_rejected_by_the_gate() -> None:
    h = make_pipeline({}, rejected_words=["rent a car"])
    response = await h.turn("I want to rent a car in Madrid")
    assert response.answer == get_refusals().off_topic_reply("en")


async def test_near_miss_accepted_by_the_gate_gets_the_capabilities_rule() -> None:
    text = "I want to rent a car in Madrid"
    h = make_pipeline({text: [parsed(req("booking_process"))]})
    await h.turn(text)

    call = h.llm.stage_calls("generation")[0]
    system = call["messages"][0]["content"]
    assert "If the data is about a different topic than the question" in system
    for topic in get_refusals().off_topic["en"].topics:
        assert topic in system
    assert h.llm.payload()["user_message"] == text


async def test_on_topic_data_that_partly_answers_is_used_not_refused() -> None:
    """ "The most popular dish" with a list of typical dishes: the data is on topic, so model B
    gets it with the partial-answer rule (not the near-miss refusal)."""

    class FakeFood:
        name = "llm_knowledge"

        async def handle(self, request: NormalizedRequest, ctx: HandlerContext) -> HandlerResult:
            assert request.destination is not None
            facts = "- Couscous, steamed semolina.\n- Brik, a thin fried pastry with egg."
            data = {"topic": "food", "facts": facts, "note": "general knowledge, verify locally"}
            return result(request, "ok", data, "llm_knowledge:fake")

    text = "c'est quoi le plat le plus populaire à Tunis"
    h = make_pipeline({text: [parsed(req("food", destination="Tunis"))]})
    h.pipeline.deps.handlers["llm_knowledge"] = FakeFood()
    response = await h.turn(text)

    payload = h.llm.payload()
    assert payload["reply_language"] == "fr"
    food = payload["results"][0]
    assert (food["subcategory"], food["status"]) == ("food", "ok")
    assert "Couscous" in food["data"]["facts"]
    system = h.llm.stage_calls("generation")[0]["messages"][0]["content"]
    assert "on the question's topic but only partly answers it" in system
    assert "Do not refuse" in system
    assert response.answer == "[generation answer]"  # model B's reply is returned as is


# 10 -----------------------------------------------------------------------------------------


async def test_mixed_language_message() -> None:
    text = "Je voudrais the weather à Dubai demain please"
    h = make_pipeline(
        {text: [parsed(req("weather", destination="Dubai", date_start="demain"))]},
        lang_overrides={text: [("fr", 0.55), ("en", 0.40)]},
    )
    response = await h.turn(text)

    assert stage(response, "language_id").details["lang"] == "fr"
    payload = h.llm.payload()
    assert payload["reply_language"] == "fr"
    assert payload["results"][0]["data"]["date"] == "2026-12-02"
    assert payload["results"][0]["status"] == "ok"


# extra cases --------------------------------------------------------------------------------


async def test_contact_human_alone_is_a_template_reply() -> None:
    text = "أريد التحدث مع موظف"
    h = make_pipeline({text: [parsed(req("contact_human"))]})
    response = await h.turn(text)

    assert response.answer == get_templates().contact_human["ar"]
    assert stage(response, "generation").details["used_llm"] is False
    assert h.llm.calls == []


async def test_partial_clarification_answers_the_complete_request() -> None:
    text = "flight to Tokyo please, and the weather in Tokyo"
    h = make_pipeline(
        {
            text: [
                parsed(
                    req("flight_search", destination="Tokyo"), req("weather", destination="Tokyo")
                )
            ]
        }
    )
    response = await h.turn(text)

    payload = h.llm.payload()
    assert statuses(payload) == [("flight_search", "missing_slots"), ("weather", "ok")]
    assert payload["results"][0]["missing_slots"] == ["origin", "date_start"]
    assert stage(response, "dialogue_state").details["pending_clarification"] == 1


async def test_invalid_model_a_output_retries_then_falls_back() -> None:
    text = "hotel in Nice from December 4 to December 6"
    good = parsed(
        req("hotel_search", destination="Nice", date_start="December 4", date_end="December 6")
    )
    bad = parsed(req("hotel_search", destination="Nice", origin="Paris"))  # slot violation
    h = make_pipeline({text: [bad]}, fallback_script={text: [good]})
    response = await h.turn(text)

    details = stage(response, "understanding").details
    assert details["path"] == "fallback"
    assert [a["model"] for a in details["attempts"]] == ["qwen_lora", "qwen_lora", "gpt_oss"]
    assert [a["valid"] for a in details["attempts"]] == [False, False, True]
    assert h.understander.calls[1][1] is not None  # retry carries the validation error
    assert h.llm.payload()["results"][0]["status"] == "ok"


async def test_model_a_failure_asks_to_rephrase() -> None:
    text = "blah blah travel"
    h = make_pipeline({text: ["not json"]})
    response = await h.turn(text)
    assert response.answer == get_templates().not_understood["en"]
    assert stage(response, "understanding").status == "stop"


async def test_model_b_failure_gives_the_unavailable_template() -> None:
    def boom(messages: Sequence[Message], stage_name: str) -> str:
        raise openai.APIConnectionError(request=None)  # type: ignore[arg-type]

    text = "baggage allowance?"
    h = make_pipeline({text: [parsed(req("flight_baggage"))]}, llm=FakeLLM(boom))
    response = await h.turn(text)
    assert response.answer == get_templates().service_unavailable["en"]
    assert "error" in stage(response, "generation").details


async def test_food_uses_a_knowledge_call_then_the_answer_call() -> None:
    text = "ما هي الأطباق المشهورة في مراكش؟"

    def responder(messages: Sequence[Message], stage_name: str) -> str:
        return "- Tagine\n- Couscous" if stage_name == "llm_knowledge" else "جواب"

    h = make_pipeline({text: [parsed(req("food", destination="مراكش"))]}, llm=FakeLLM(responder))
    response = await h.turn(text)

    assert [c["stage"] for c in h.llm.calls] == ["llm_knowledge", "generation"]
    data = h.llm.payload()["results"][0]["data"]
    assert data["facts"] == "- Tagine\n- Couscous"
    assert data["note"] == "general knowledge, verify locally"
    assert response.answer == "جواب"


@pytest.mark.parametrize("session_b", ["other"])
async def test_sessions_do_not_share_state(session_b: str) -> None:
    first = "hotel in Rome from December 3 to December 5"
    follow = "weather there?"
    h = make_pipeline(
        {
            first: [
                parsed(
                    req(
                        "hotel_search",
                        destination="Rome",
                        date_start="December 3",
                        date_end="December 5",
                    )
                )
            ],
            follow: [parsed(req("weather"))],
        }
    )
    await h.turn(first, session="a")
    response = await h.turn(follow, session=session_b)
    assert stage(response, "dialogue_state").status == "stop"  # nothing to carry over
    assert response.answer == get_templates().question("en", [("weather", ["destination"])])


async def test_end_date_before_start_date_asks_for_the_dates() -> None:
    text = "hotel in Rome from December 10 to December 4"
    h = make_pipeline(
        {
            text: [
                parsed(
                    req(
                        "hotel_search",
                        destination="Rome",
                        date_start="December 10",
                        date_end="December 4",
                    )
                )
            ]
        }
    )
    response = await h.turn(text)

    assert response.answer == get_templates().question(
        "en", [("hotel_search", ["date_start", "date_end"])]
    )
    assert "the check-in date and the check-out date" in response.answer
    assert h.llm.calls == []


async def test_duration_follows_a_start_date_given_in_the_clarification() -> None:
    first = "un hôtel à Rome pour 3 nuits"
    second = "à partir du 10 décembre"
    combined = f"{first}\n{second}"
    h = make_pipeline(
        {
            first: [parsed(req("hotel_search", destination="Rome", date_end="3 nuits"))],
            combined: [
                parsed(
                    req(
                        "hotel_search",
                        destination="Rome",
                        date_start="10 décembre",
                        date_end="3 nuits",
                    )
                )
            ],
        }
    )
    ask = await h.turn(first)
    assert ask.answer == get_templates().question("fr", [("hotel_search", ["date_start"])])

    await h.turn(second)
    data = h.llm.payload()["results"][0]["data"]
    assert (data["check_in"], data["check_out"], data["nights"]) == ("2026-12-10", "2026-12-13", 3)


# country instead of a city ------------------------------------------------------------------


async def test_country_fill_asks_which_city_then_answers() -> None:
    first = "météo en Italie demain"
    h = make_pipeline(
        {
            first: [parsed(req("weather", date_start="demain"))],  # model A left it empty
            f"{first}\nMilan": [parsed(req("weather", destination="Milan", date_start="demain"))],
        }
    )
    ask = await h.turn(first)
    assert ask.answer == get_templates().which_city("fr", "Italie", ["Rome", "Milan"])
    norm = stage(ask, "normalization").details["requests"][0]
    assert norm["destination_source"] == "country_fill"
    assert norm["city_choice"] == {"destination": {"country": "IT", "cities": ["rome", "milan"]}}
    assert h.services.calls_to(OWM) == []

    answer = await h.turn("Milan")
    weather = h.llm.payload()["results"][0]
    assert (weather["subcategory"], weather["status"]) == ("weather", "ok")
    assert weather["data"]["city"]["name"]["en"] == "Milan"
    assert answer.answer == "[generation answer]"


async def test_country_fill_outside_the_catalog_gets_the_unsupported_reply() -> None:
    text = "what's the weather in Norway"
    h = make_pipeline({text: [parsed(req("weather"))]})
    await h.turn(text)
    result = h.llm.payload()["results"][0]
    assert result["status"] == "unsupported"
    assert result["data"]["places_not_covered"] == {"destination": "Norway"}
    assert h.services.calls_to(OWM) == []


async def test_country_choice_next_to_an_answered_request_goes_to_model_b() -> None:
    text = "baggage rules, and a hotel in Japan from December 10 to December 12"
    h = make_pipeline(
        {
            text: [
                parsed(
                    req("flight_baggage"),
                    req("hotel_search", date_start="December 10", date_end="December 12"),
                )
            ]
        }
    )
    await h.turn(text)
    baggage, hotel = h.llm.payload()["results"]
    assert baggage["status"] == "ok"
    assert hotel["status"] == "missing_slots" and hotel["missing_slots"] == ["destination"]
    choose = hotel["data"]["choose_city"]["destination"]
    assert choose["country"]["en"] == "Japan"
    assert [c["en"] for c in choose["cities"]] == ["Tokyo", "Osaka"]
