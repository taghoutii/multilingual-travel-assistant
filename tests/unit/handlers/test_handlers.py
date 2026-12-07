"""Handlers with mocked HTTP and LLM calls."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import httpx2
import pytest

from tests.fakes import TODAY, FakeLLM, FakeServices, _forecast_body, secrets
from travel_agent.core.schemas import Entities, Request
from travel_agent.handlers.base import HandlerContext, get_json, run_handler
from travel_agent.handlers.currency import CurrencyHandler
from travel_agent.handlers.flights import FlightsHandler, distance_km
from travel_agent.handlers.hotels import HotelsHandler
from travel_agent.handlers.llm_knowledge import KnowledgeHandler
from travel_agent.handlers.policy import PolicyHandler
from travel_agent.handlers.template import TemplateHandler
from travel_agent.handlers.weather import WeatherHandler, summarize_day
from travel_agent.normalization.lookups import get_lookups
from travel_agent.normalization.normalize import NormalizedRequest, normalize_request
from travel_agent.pipeline.templates import get_templates


def norm(sub: str, **entities: Any) -> NormalizedRequest:
    request = Request.model_validate({"subcategory": sub, "entities": Entities(**entities)})
    return normalize_request(request, "en", TODAY, get_lookups())


def context(services: FakeServices | None = None, llm: FakeLLM | None = None) -> HandlerContext:
    services = services or FakeServices()
    return HandlerContext(
        lang="fr", today=TODAY, http=services.client(), secrets=secrets(), llm=llm
    )


# ---- weather --------------------------------------------------------------------------------


async def test_weather_current_when_no_date() -> None:
    services = FakeServices()
    res = await WeatherHandler().handle(norm("weather", destination="Tunis"), context(services))
    assert res.status == "ok" and res.source == "openweathermap:current"
    assert res.data["current"]["wind_kmh"] == 10.8
    params = services.requests[0].url.params
    assert params["units"] == "metric" and params["appid"] == "owm-test-key"


async def test_weather_forecast_day_summary() -> None:
    services = FakeServices()
    res = await WeatherHandler().handle(
        norm("weather", destination="Tunis", date_start="December 3"), context(services)
    )
    assert res.status == "ok" and res.data["date"] == "2026-12-03"
    assert res.data["forecast"]["temperature_min_c"] == 12.0
    assert res.data["forecast"]["temperature_max_c"] == 23.0
    assert res.data["forecast"]["max_precipitation_probability_percent"] == 20


def test_forecast_uses_the_city_local_day() -> None:
    body = _forecast_body(TODAY, days=2)
    body["city"]["timezone"] = 3 * 3600  # UTC+3: the 21:00 UTC entry is the next local day
    summary = summarize_day(body, TODAY + timedelta(days=2))
    assert summary is not None  # only that shifted entry falls on day + 2
    assert summary["temperature_max_c"] == 23.0


@pytest.mark.parametrize(("span", "reason"), [("December 20", "beyond_forecast_range")])
async def test_weather_out_of_range_makes_no_call(span: str, reason: str) -> None:
    services = FakeServices()
    res = await WeatherHandler().handle(
        norm("weather", destination="Paris", date_start=span), context(services)
    )
    assert res.status == "unavailable" and res.data["reason"] == reason
    assert services.requests == []


async def test_weather_past_date() -> None:
    request = norm("weather", destination="Paris")
    request.date_start = TODAY - timedelta(days=2)
    res = await WeatherHandler().handle(request, context())
    assert res.status == "unavailable" and res.data["reason"] == "past_date"


# ---- currency -------------------------------------------------------------------------------


async def test_currency_conversion() -> None:
    req = norm("currency_exchange", currency_from="euros", currency_to="dinars", amount=100)
    res = await CurrencyHandler().handle(req, context())
    assert res.status == "ok"
    assert res.data | {"updated": None} == {
        "from": "EUR",
        "to": "TND",
        "amount": 100,
        "rate": 3.38,
        "converted_amount": 338.0,
        "updated": None,
    }


async def test_unknown_currency_code_is_unavailable() -> None:
    req = norm("currency_exchange", currency_from="XYZ", currency_to="EUR")
    res = await CurrencyHandler().handle(req, context())
    assert res.status == "unavailable"


async def test_same_currency_needs_no_call() -> None:
    services = FakeServices()
    req = norm("currency_exchange", currency_from="EUR", currency_to="euros", amount=5)
    res = await CurrencyHandler().handle(req, context(services))
    assert res.data["converted_amount"] == 5 and services.requests == []


# ---- flights --------------------------------------------------------------------------------


async def test_flights_are_deterministic_and_priced_for_all_travelers() -> None:
    req = norm(
        "flight_search",
        origin="Paris",
        destination="Rome",
        date_start="December 12",
        date_end="December 19",
        travelers=3,
    )
    first = await FlightsHandler().handle(req, context())
    second = await FlightsHandler().handle(req, context())
    assert first.data == second.data
    offer = first.data["outbound"][0]
    assert offer["total_price_eur"] == offer["price_per_traveler_eur"] * 3
    assert offer["stops"] == 0 and len(first.data["return"]) == 3
    prices = [o["total_price_eur"] for o in first.data["outbound"]]
    assert prices == sorted(prices)


async def test_long_flights_stop_at_a_hub() -> None:
    req = norm("flight_search", origin="Tokyo", destination="Casablanca", date_start="December 12")
    res = await FlightsHandler().handle(req, context())
    assert all(o["stops"] == 1 for o in res.data["outbound"])
    assert distance_km((35.68, 139.69), (33.57, -7.59)) > 6000


async def test_same_city_flight_is_an_error() -> None:
    req = norm("flight_search", origin="Paris", destination="Paris", date_start="December 12")
    res = await FlightsHandler().handle(req, context())
    assert res.status == "error"


async def test_out_of_catalog_origin_is_unsupported() -> None:
    req = norm("flight_search", origin="Oslo", destination="Paris", date_start="December 12")
    res = await FlightsHandler().handle(req, context())
    assert res.status == "unsupported"


# ---- hotels ---------------------------------------------------------------------------------


async def test_hotels_per_night_budget_in_euros() -> None:
    req = norm(
        "hotel_search",
        destination="Paris",
        date_start="December 3",
        date_end="December 6",
        travelers=2,
        budget_amount=150,
        budget_currency="euros",
    )
    res = await HotelsHandler().handle(req, context())
    assert res.data["nights"] == 3 and res.data["rooms"] == 1
    assert res.data["budget_basis"] == "per_night"
    assert all(h["price_per_night_eur"] <= 150 for h in res.data["hotels"])
    assert res.data["hotels"], "Paris has a hotel under 150 EUR a night"


async def test_hotels_budget_converted_and_no_match_gives_closest_option() -> None:
    req = norm(
        "hotel_search",
        destination="Paris",
        date_start="December 3",
        date_end="December 5",
        budget_amount=30,
        budget_currency="dinars",
    )
    res = await HotelsHandler().handle(req, context())
    assert res.data["budget"]["in_eur"] == pytest.approx(8.88)
    assert res.data["hotels"] == [] and res.data["no_hotel_within_budget"] is True
    assert res.data["closest_option"]["name"].endswith("Paris")


async def test_hotels_budget_not_applied_when_conversion_fails() -> None:
    req = norm(
        "hotel_search",
        destination="Rome",
        date_start="December 3",
        date_end="December 5",
        budget_amount=100,
        budget_currency="dollars",
    )
    services = FakeServices(fail={"exchangerate": [500, 500]})
    res = await HotelsHandler().handle(req, context(services))
    assert res.status == "ok" and "budget_not_applied" in res.data
    assert len(res.data["hotels"]) == 3


async def test_four_travelers_need_two_rooms() -> None:
    req = norm(
        "hotel_search",
        destination="Rome",
        date_start="December 3",
        date_end="December 4",
        travelers=4,
    )
    res = await HotelsHandler().handle(req, context())
    hotel = res.data["hotels"][0]
    assert res.data["rooms"] == 2
    assert hotel["price_per_night_eur"] == 2 * hotel["price_per_room_per_night_eur"]


# ---- policy, knowledge, template ------------------------------------------------------------


async def test_policy_document_and_visa_destination() -> None:
    res = await PolicyHandler().handle(norm("visa_documents", destination="Japon"), context())
    assert res.status == "ok" and res.source == "policy:visa_documents.md"
    assert "embassy" in res.data["document"] and res.data["destination"]["country"] == "JP"
    other = await PolicyHandler().handle(norm("visa_documents", destination="Norway"), context())
    assert other.status == "unsupported"


async def test_knowledge_facts_are_flagged() -> None:
    llm = FakeLLM(lambda messages, stage: "- Pasta carbonara")
    res = await KnowledgeHandler().handle(norm("food", destination="Rome"), context(llm=llm))
    assert res.data["facts"] == "- Pasta carbonara"
    assert res.data["note"] == "general knowledge, verify locally"
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "Topic: food" in prompt and "Destination: Rome (IT)" in prompt
    assert llm.calls[0]["extra_body"] == {"reasoning_effort": "low"}


async def test_knowledge_skips_the_call_for_unsupported_places() -> None:
    llm = FakeLLM()
    res = await KnowledgeHandler().handle(norm("attractions", destination="Oslo"), context(llm=llm))
    assert res.status == "unsupported" and llm.calls == []


async def test_contact_template_in_the_user_language() -> None:
    res = await TemplateHandler().handle(norm("contact_human"), context())
    assert res.data["reply"] == get_templates().contact_human["fr"]


# ---- base helpers ---------------------------------------------------------------------------


async def test_get_json_retries_transport_errors_once() -> None:
    calls: list[int] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx2.ReadTimeout("slow", request=request)
        return httpx2.Response(200, json={"ok": True})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    status, body = await get_json(client, "https://x.test/a", timeout_s=5, retries=1)
    assert (status, body, len(calls)) == (200, {"ok": True}, 2)


async def test_run_handler_turns_exceptions_into_error_results() -> None:
    class Broken:
        name = "broken"

        async def handle(self, req: NormalizedRequest, ctx: HandlerContext) -> Any:
            raise RuntimeError("boom")

    res = await run_handler(Broken(), norm("weather", destination="Rome"), context())
    assert res.status == "error" and res.source == "handler:broken"


def test_knowledge_prompt_keeps_only_the_requested_topic() -> None:
    from travel_agent.handlers.llm_knowledge import knowledge_prompt

    food = knowledge_prompt("food", "Tunis (TN)")
    assert '- for "food":' in food and '"attractions"' not in food
    assert "Topic: food" in food and "Destination: Tunis (TN)" in food
    assert "{{" not in food
    sights = knowledge_prompt("attractions", "Rome (IT)")
    assert '- for "attractions":' in sights and '"food"' not in sights
    with pytest.raises(ValueError):
        knowledge_prompt("weather", "Rome (IT)")
