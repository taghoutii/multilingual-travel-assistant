from __future__ import annotations

from typing import Any

import jsonschema
import pytest

from travel_agent.core.taxonomy import get_taxonomy
from travel_agent.understanding.prompt import parse_output, target_json
from travel_agent.understanding.schema import decoding_schema, entity_types, prompt_schema

VALUES = {"string": "x", "integer": 2, "number": 10.5}


def full_request(subcategory: str) -> dict[str, Any]:
    spec = get_taxonomy().subcategories[subcategory]
    types = entity_types()
    return {"subcategory": subcategory, "entities": {s: VALUES[types[s]] for s in spec.slots}}


@pytest.mark.parametrize("subcategory", list(get_taxonomy().subcategories))
def test_decoding_schema_accepts_every_subcategory_with_all_slots(subcategory: str) -> None:
    jsonschema.validate({"requests": [full_request(subcategory)]}, decoding_schema())


def test_decoding_schema_accepts_partial_entities_and_multi_requests() -> None:
    doc = {
        "requests": [
            {"subcategory": "flight_search", "entities": {"destination": "Rome"}},
            {"subcategory": "hotel_search", "entities": {}},
            {"subcategory": "contact_human", "entities": {}},
        ]
    }
    jsonschema.validate(doc, decoding_schema())


@pytest.mark.parametrize(
    "doc",
    [
        {"requests": [{"subcategory": "food", "entities": {"date_start": "demain"}}]},  # not a slot
        {"requests": [{"subcategory": "contact_human", "entities": {"destination": "Rome"}}]},
        {"requests": [{"subcategory": "car_rental", "entities": {}}]},
        {"requests": []},
        {"requests": [{"subcategory": "food", "entities": {}}] * 4},
        {"requests": [{"subcategory": "food"}]},
        {"requests": [{"subcategory": "flight_search", "entities": {"travelers": 0}}]},
        {"requests": [{"subcategory": "food", "entities": {}}], "extra": 1},
    ],
)
def test_decoding_schema_rejects(doc: dict[str, Any]) -> None:
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(doc, decoding_schema())


def test_prompt_schema_is_generic() -> None:
    schema = prompt_schema()
    item = schema["properties"]["requests"]["items"]
    assert item["properties"]["subcategory"]["enum"] == list(get_taxonomy().subcategories)
    assert set(item["properties"]["entities"]["properties"]) == set(entity_types())
    # any field is allowed in any request here; the slot rule is enforced by decoding_schema
    jsonschema.validate(
        {"requests": [{"subcategory": "food", "entities": {"date_start": "x"}}]}, schema
    )


def test_keys_ordered_subcategory_then_entities() -> None:
    for alt in decoding_schema()["properties"]["requests"]["items"]["anyOf"]:
        assert list(alt["properties"]) == ["subcategory", "entities"]
        fields = list(alt["properties"]["entities"]["properties"])
        assert fields == [f for f in entity_types() if f in fields]


def test_null_entities_are_dropped_before_validation() -> None:
    raw = (
        '{"requests":[{"subcategory":"weather",'
        '"entities":{"destination":"Rome","date_start":null}}]}'
    )
    jsonschema.validate(parse_output(raw).model_dump(exclude_none=True), decoding_schema())


def test_gold_targets_validate_against_the_decoding_schema() -> None:
    import json

    label = {"requests": [full_request("hotel_search"), full_request("weather")]}
    jsonschema.validate(json.loads(target_json(label)), decoding_schema())


def test_schema_hash_changes_with_the_schema() -> None:
    from travel_agent.understanding.schema import schema_sha256

    assert schema_sha256(None) is None
    decoding, generic = schema_sha256(decoding_schema()), schema_sha256(prompt_schema())
    assert decoding == schema_sha256(decoding_schema()) and decoding != generic
