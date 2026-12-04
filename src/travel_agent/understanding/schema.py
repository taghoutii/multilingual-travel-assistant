"""JSON Schemas of the understanding output, built from the taxonomy and the Entities model.

- `prompt_schema()`: the generic schema shown in the prompt (any entity field in any request).
- `decoding_schema()`: the schema used to constrain generation. One alternative per subcategory,
  each allowing only that subcategory's slots, so constrained decoding enforces the slot rules
  stated in the prompt. Keys are ordered as in the prompt schema (subcategory, then entities).
- `decoding_schema(strict=True)`: the same constraint in the form Groq's strict mode accepts
  (every property required, so absent entities are written as null and dropped when parsing).
- `schema_sha256()`: hash of the schema enforced at generation, recorded in a run's identity.
"""

from __future__ import annotations

import hashlib
import json
import types
from typing import Any, Union, get_args, get_origin

from travel_agent.core.config import get_settings
from travel_agent.core.schemas import Entities
from travel_agent.core.taxonomy import Taxonomy, get_taxonomy

_JSON_TYPES = {str: "string", int: "integer", float: "number"}


def entity_types() -> dict[str, str]:
    """Entities field -> JSON type, in schema order."""
    out: dict[str, str] = {}
    for name, field in Entities.model_fields.items():
        annotation = field.annotation
        if get_origin(annotation) in (Union, types.UnionType):
            args = [a for a in get_args(annotation) if a is not type(None)]
            annotation = args[0]
        out[name] = _JSON_TYPES[annotation]  # type: ignore[index]
    return out


def _entity_property(json_type: str, nullable: bool) -> dict[str, Any]:
    prop: dict[str, Any] = {"type": [json_type, "null"] if nullable else json_type}
    if json_type == "integer":
        prop["minimum"] = 1
    elif json_type == "number":
        prop["minimum"] = 0
    return prop


def _wrap(request_schema: dict[str, Any], max_requests: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "requests": {
                "type": "array",
                "items": request_schema,
                "minItems": 1,
                "maxItems": max_requests,
            }
        },
        "required": ["requests"],
        "additionalProperties": False,
    }


def prompt_schema(taxonomy: Taxonomy | None = None) -> dict[str, Any]:
    taxonomy = taxonomy or get_taxonomy()
    entities = {name: _entity_property(t, nullable=False) for name, t in entity_types().items()}
    request = {
        "type": "object",
        "properties": {
            "subcategory": {"type": "string", "enum": list(taxonomy.subcategories)},
            "entities": {
                "type": "object",
                "properties": entities,
                "additionalProperties": False,
            },
        },
        "required": ["subcategory", "entities"],
        "additionalProperties": False,
    }
    return _wrap(request, get_settings().max_sub_requests)


def decoding_schema(taxonomy: Taxonomy | None = None, *, strict: bool = False) -> dict[str, Any]:
    taxonomy = taxonomy or get_taxonomy()
    types_by_field = entity_types()
    alternatives = []
    for name, spec in taxonomy.subcategories.items():
        slots = [f for f in types_by_field if f in spec.slots]  # schema order
        entities: dict[str, Any] = {
            "type": "object",
            "properties": {f: _entity_property(types_by_field[f], strict) for f in slots},
            "additionalProperties": False,
        }
        if strict and slots:
            # Groq rejects `required` next to an empty `properties` (read as missing)
            entities["required"] = slots
        alternatives.append(
            {
                "type": "object",
                "properties": {
                    "subcategory": {"type": "string", "enum": [name]},
                    "entities": entities,
                },
                "required": ["subcategory", "entities"],
                "additionalProperties": False,
            }
        )
    return _wrap({"anyOf": alternatives}, get_settings().max_sub_requests)


def schema_sha256(schema: dict[str, Any] | None) -> str | None:
    """SHA-256 of a schema as sent (key order kept: it fixes the output order). None = no schema."""
    if schema is None:
        return None
    text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()
