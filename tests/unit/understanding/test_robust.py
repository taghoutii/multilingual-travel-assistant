from __future__ import annotations

import json
import logging

import pytest

from travel_agent.core.logging_setup import LOGGER_NAME
from travel_agent.core.schemas import ParsedQuery
from travel_agent.understanding.base import Prediction, Understander
from travel_agent.understanding.prompt import InvalidOutputError, parse_output
from travel_agent.understanding.robust import RobustUnderstander

GOOD = '{"requests":[{"subcategory":"contact_human","entities":{}}]}'
BAD = '{"requests":['


class Scripted(Understander):
    def __init__(self, name: str, outputs: list[str]) -> None:
        self.name = name
        self.outputs = outputs
        self.calls: list[str | None] = []

    async def predict(self, text: str, feedback: str | None = None) -> Prediction:
        self.calls.append(feedback)
        raw = self.outputs[len(self.calls) - 1]
        try:
            return Prediction(parse_output(raw), True, raw, 1.0)
        except InvalidOutputError as error:
            return Prediction(None, False, raw, 1.0, error=str(error))


@pytest.fixture
def logs(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    logger = logging.getLogger(LOGGER_NAME)
    logger.propagate = True
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    return caplog


async def test_valid_first_answer_needs_no_retry(logs: pytest.LogCaptureFixture) -> None:
    primary, fallback = Scripted("qwen", [GOOD]), Scripted("gpt", [])
    result = await RobustUnderstander(primary, fallback).parse_with_trace("x")
    assert result.path == "primary" and isinstance(result.parsed, ParsedQuery)
    assert primary.calls == [None] and fallback.calls == []
    assert not [r for r in logs.records if r.getMessage().startswith("understanding_")]


async def test_retry_appends_the_validation_error(logs: pytest.LogCaptureFixture) -> None:
    primary = Scripted("qwen", [BAD, GOOD])
    result = await RobustUnderstander(primary, Scripted("gpt", [])).parse_with_trace("x")
    assert result.path == "retry"
    feedback = primary.calls[1]
    assert feedback is not None and BAD in feedback and "not valid JSON" in feedback
    retry = [r for r in logs.records if r.getMessage() == "understanding_retry"]
    assert len(retry) == 1 and "not valid JSON" in retry[0].error  # type: ignore[attr-defined]


async def test_fallback_after_failed_retry(logs: pytest.LogCaptureFixture) -> None:
    primary, fallback = Scripted("qwen", [BAD, BAD]), Scripted("gpt_oss", [GOOD])
    result = await RobustUnderstander(primary, fallback).parse_with_trace("x")
    assert result.path == "fallback" and len(result.attempts) == 3
    assert fallback.calls == [None]
    events = [r.getMessage() for r in logs.records]
    assert events.count("understanding_retry") == 1
    assert events.count("understanding_fallback") == 1
    record = next(r for r in logs.records if r.getMessage() == "understanding_fallback")
    assert "qwen invalid after 1 retry" in record.error  # type: ignore[attr-defined]


async def test_everything_invalid_raises(logs: pytest.LogCaptureFixture) -> None:
    robust = RobustUnderstander(Scripted("qwen", [BAD, BAD]), Scripted("gpt_oss", [BAD]))
    with pytest.raises(InvalidOutputError, match="gpt_oss"):
        await robust.parse("x")
    assert any(r.getMessage() == "understanding_failed" for r in logs.records)


async def test_no_fallback_configured_raises() -> None:
    with pytest.raises(InvalidOutputError, match="qwen"):
        await RobustUnderstander(Scripted("qwen", [BAD, BAD]), None).parse("x")


def test_retry_note_is_json_safe() -> None:
    from travel_agent.understanding.prompt import retry_note

    assert json.dumps(retry_note('{"a": "b"}', "err"))
