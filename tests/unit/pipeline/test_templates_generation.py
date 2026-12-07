from __future__ import annotations

import json
from datetime import date

import pytest
from pydantic import ValidationError

from travel_agent.core.config import CONFIG_DIR, read_yaml
from travel_agent.core.schemas import HandlerResult, Subcategory
from travel_agent.core.taxonomy import get_taxonomy
from travel_agent.gate.refusals import get_refusals
from travel_agent.pipeline.generation import build_messages, system_prompt
from travel_agent.pipeline.templates import ClarifyTemplates, get_templates


def test_every_required_slot_has_a_label_in_every_language() -> None:
    templates = get_templates()
    templates.check_taxonomy(get_taxonomy())
    for lang in ("fr", "en", "ar"):
        for name, spec in get_taxonomy().subcategories.items():
            if spec.required_slots:
                question = templates.question(lang, [(name, list(spec.required_slots))])
                assert "{" not in question


def test_question_wording() -> None:
    t = get_templates()
    assert t.question("en", [("currency_exchange", ["currency_from", "currency_to"])]) == (
        "To convert the currency, could you tell me the currency to convert from and the "
        "currency to convert to?"
    )
    assert t.question("ar", [("weather", ["destination"])]) == (
        "لكي أطّلع على حالة الطقس، يُرجى تحديد المدينة."
    )
    two = t.question("fr", [("flight_search", ["origin"]), ("weather", ["destination"])])
    assert two.count("\n") == 1


def test_missing_language_is_rejected() -> None:
    raw = read_yaml(CONFIG_DIR / "clarify_templates.yaml")
    del raw["not_understood"]["ar"]
    with pytest.raises(ValidationError):
        ClarifyTemplates.model_validate(raw)


def test_generation_prompt_has_the_capabilities_in_the_user_language() -> None:
    refusals = get_refusals()
    prompt = system_prompt("fr", refusals)
    assert "{{" not in prompt
    assert "; ".join(refusals.off_topic["fr"].topics) in prompt


def test_generation_payload() -> None:
    result = HandlerResult(
        subcategory=Subcategory("flight_baggage"),
        status="ok",
        data={"document": "x"},
        source="policy:flight_baggage.md",
    )
    messages = build_messages("bagages ?", "fr", date(2026, 12, 1), [result], get_refusals())
    payload = json.loads(messages[1]["content"])
    assert payload == {
        "user_message": "bagages ?",
        "reply_language": "fr",
        "today": "2026-12-01",
        "results": [
            {
                "subcategory": "flight_baggage",
                "status": "ok",
                "data": {"document": "x"},
                "missing_slots": [],
                "source": "policy:flight_baggage.md",
            }
        ],
    }
