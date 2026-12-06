from __future__ import annotations

import json

import pytest

from travel_agent.core.schemas import Entities
from travel_agent.core.taxonomy import get_taxonomy
from travel_agent.understanding.prompt import (
    InvalidOutputError,
    build_messages,
    parse_output,
    retry_note,
    system_prompt,
    target_json,
)
from travel_agent.understanding.schema import prompt_schema


def test_prompt_lists_taxonomy_entities_and_schema() -> None:
    prompt = system_prompt()
    assert "{{" not in prompt
    for name, spec in get_taxonomy().subcategories.items():
        slots = ", ".join(spec.slots) or "none"
        assert f"| {name} | {spec.description} | {slots} |" in prompt
    for field in Entities.model_fields:
        assert f"| {field} |" in prompt
    assert json.dumps(prompt_schema(), ensure_ascii=False, separators=(",", ":")) in prompt


def test_prompt_has_no_worked_examples() -> None:
    schema = json.dumps(prompt_schema(), ensure_ascii=False, separators=(",", ":"))
    prompt = system_prompt().replace(schema, "")  # the only JSON in the prompt is the schema
    assert '{"' not in prompt and '"subcategory"' not in prompt


def test_messages_system_then_user() -> None:
    messages = build_messages("vol paris lisbonne")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == system_prompt()
    assert messages[1]["content"] == "vol paris lisbonne"


def test_retry_feedback_is_appended_to_the_user_message() -> None:
    note = retry_note('{"requests":[]}', "schema error at requests: too short")
    messages = build_messages("vol paris lisbonne", note)
    user = messages[1]["content"]
    assert user.startswith("vol paris lisbonne\n\n")
    assert '{"requests":[]}' in user and "too short" in user
    assert messages[0]["content"] == system_prompt()


def test_target_is_compact_ordered_and_omits_absent_fields() -> None:
    label = {
        "requests": [
            {
                "subcategory": "currency_exchange",
                "entities": {"amount": 500.0, "currency_to": "euros", "currency_from": "dinars"},
            },
            {"subcategory": "contact_human", "entities": {}},
        ]
    }
    assert target_json(label) == (
        '{"requests":[{"subcategory":"currency_exchange","entities":'
        '{"currency_from":"dinars","currency_to":"euros","amount":500}},'
        '{"subcategory":"contact_human","entities":{}}]}'
    )


def test_target_keeps_non_ascii_text() -> None:
    label = {"requests": [{"subcategory": "food", "entities": {"destination": "أبوظبي"}}]}
    assert "أبوظبي" in target_json(label)


def test_parse_output_drops_nulls() -> None:
    raw = (
        '{"requests":[{"subcategory":"weather",'
        '"entities":{"destination":"Rome","date_start":null}}]}'
    )
    parsed = parse_output(raw)
    assert parsed.requests[0].entities.destination == "Rome"
    assert parsed.requests[0].entities.date_start is None


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("not json", "not valid JSON"),
        ('{"requests":[{"subcategory":"weather"', "not valid JSON"),
        ('{"requests":[]}', "schema error at requests"),
        ('{"requests":[{"subcategory":"car_rental","entities":{}}]}', "schema error"),
        ('{"requests":[{"subcategory":"food","entities":{"city":"Rome"}}]}', "schema error"),
        (
            '{"requests":' + json.dumps([{"subcategory": "food", "entities": {}}] * 4) + "}",
            "at most 3",
        ),
    ],
)
def test_parse_output_errors(raw: str, message: str) -> None:
    with pytest.raises(InvalidOutputError, match=message):
        parse_output(raw)


@pytest.mark.parametrize(
    ("entities_by_request", "message"),
    [
        (
            [("weather", {"destination": "Rome", "origin": "Paris"})],
            r"requests\.0.*weather.*origin",
        ),
        ([("flight_baggage", {"destination": "Rome"})], r"flight_baggage has no slot destination"),
        (
            [("food", {"destination": "Rome"}), ("currency_exchange", {"travelers": 2})],
            r"requests\.1.*currency_exchange.*travelers",
        ),
        ([("hotel_search", {"origin": "Tunis", "amount": 3})], "has no slot origin, amount"),
    ],
)
def test_parse_output_rejects_slots_outside_the_subcategory(
    entities_by_request: list[tuple[str, dict[str, object]]], message: str
) -> None:
    raw = json.dumps(
        {"requests": [{"subcategory": s, "entities": e} for s, e in entities_by_request]}
    )
    with pytest.raises(InvalidOutputError, match=message):
        parse_output(raw)


def test_parse_output_accepts_own_slots_and_null_extras() -> None:
    parsed = parse_output(
        '{"requests":[{"subcategory":"visa_documents","entities":{"destination":"Japon"}},'
        '{"subcategory":"food","entities":{"destination":"Rome","origin":null}}]}'
    )  # an absent (null) slot is not a violation
    assert [r.entities.destination for r in parsed.requests] == ["Japon", "Rome"]
    assert parsed.requests[1].entities.origin is None
