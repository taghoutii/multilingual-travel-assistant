"""The shared understanding prompt and the output format.

All generative contenders (Qwen prompted, Qwen + LoRA, gpt-oss-120b) use `build_messages`: a
system message with prompts/understanding.md (taxonomy, slots, rules, JSON Schema; no examples)
and a user message with the customer's text. The expected answer is `target_json`: compact JSON,
keys in schema order, absent entities omitted.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from pydantic import ValidationError

from travel_agent.core.config import PROJECT_ROOT, get_settings
from travel_agent.core.schemas import Entities, ParsedQuery
from travel_agent.core.taxonomy import Taxonomy, get_taxonomy
from travel_agent.understanding.schema import entity_types, prompt_schema

PROMPTS_DIR = PROJECT_ROOT / "prompts"
PROMPT_PATH = PROMPTS_DIR / "understanding.md"
RETRY_PATH = PROMPTS_DIR / "understanding_retry.md"

Message = dict[str, str]


class InvalidOutputError(ValueError):
    """Invalid model output: bad JSON, schema violation or a slot outside its subcategory."""


def compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def render_prompt(template: str, taxonomy: Taxonomy) -> str:
    rows = []
    for name, spec in taxonomy.subcategories.items():
        if not spec.description:
            raise ValueError(f"taxonomy: {name} has no description")
        slots = ", ".join(spec.slots) or "none"
        rows.append(f"| {name} | {spec.description} | {slots} |")
    types_by_field = entity_types()
    entity_rows = [
        f"| {name} | {field.description} | {types_by_field[name]} |"
        for name, field in Entities.model_fields.items()
    ]
    values = {
        "max_requests": str(get_settings().max_sub_requests),
        "subcategories": "\n".join(rows),
        "entities": "\n".join(entity_rows),
        "schema": compact_json(prompt_schema(taxonomy)),
    }
    text = template
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise ValueError("unresolved placeholder in the understanding prompt")
    return text.strip() + "\n"


@lru_cache(maxsize=1)
def system_prompt() -> str:
    return render_prompt(PROMPT_PATH.read_text("utf-8"), get_taxonomy())


def retry_note(previous: str, error: str) -> str:
    """Text appended to the user message when retrying after an invalid output."""
    template = RETRY_PATH.read_text("utf-8")
    return template.replace("{{previous}}", previous.strip()).replace("{{error}}", error)


def build_messages(text: str, feedback: str | None = None) -> list[Message]:
    user = text if feedback is None else text + feedback
    return [{"role": "system", "content": system_prompt()}, {"role": "user", "content": user}]


def target_json(parsed: ParsedQuery | dict[str, Any]) -> str:
    """Compact gold answer: keys in schema order, absent entities omitted, entities {} kept."""
    if isinstance(parsed, dict):
        parsed = ParsedQuery.model_validate(parsed)
    return compact_json(_whole_numbers(parsed.model_dump(mode="json", exclude_none=True)))


def _whole_numbers(obj: Any) -> Any:
    """500.0 -> 500, so amounts read as written."""
    if isinstance(obj, dict):
        return {k: _whole_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_whole_numbers(v) for v in obj]
    if isinstance(obj, float) and obj.is_integer():
        return int(obj)
    return obj


def _drop_nulls(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _drop_nulls(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_drop_nulls(v) for v in obj]
    return obj


def parse_output(raw: str, taxonomy: Taxonomy | None = None) -> ParsedQuery:
    """Parse and check a model answer; the same check for every generative contender.

    Valid = JSON, a valid `ParsedQuery`, and each request uses only its subcategory's slots
    (taxonomy.yaml). A slot outside them makes the whole output invalid: it is never stripped.
    Null entities are dropped first (an answer may write an absent slot as null instead of
    omitting it; both mean the same).
    """
    text = raw.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise InvalidOutputError(f"not valid JSON: {error.msg} at position {error.pos}") from error
    try:
        parsed = ParsedQuery.model_validate(_drop_nulls(data))
    except ValidationError as error:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        raise InvalidOutputError(f"schema error at {location or 'root'}: {first['msg']}") from error
    check_slots(parsed, taxonomy)
    return parsed


def check_slots(parsed: ParsedQuery, taxonomy: Taxonomy | None = None) -> None:
    """Raise InvalidOutputError if a request has an entity that is not a slot of its subcategory."""
    taxonomy = taxonomy or get_taxonomy()
    for i, request in enumerate(parsed.requests):
        name = request.subcategory.value
        extra = set(request.entities.model_dump(exclude_none=True)) - set(
            taxonomy.subcategories[name].slots
        )
        if extra:
            fields = [f for f in Entities.model_fields if f in extra]  # schema order
            raise InvalidOutputError(
                f"slot error at requests.{i}.entities: {name} has no slot {', '.join(fields)}"
            )
