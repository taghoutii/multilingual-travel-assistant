"""Benchmark runs: saved as they go, resumed by skipping written ids, stopped on daily limits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from travel_agent.core.rate_limit import DailyLimitReached
from travel_agent.core.schemas import ParsedQuery
from travel_agent.understanding.base import Prediction, Understander, read_predictions
from travel_agent.understanding.runner import (
    RunMismatchError,
    check_resumable,
    meta_path,
    run_predictions,
)

LABEL = ParsedQuery.model_validate({"requests": [{"subcategory": "contact_human", "entities": {}}]})
RECORDS = [{"id": f"q{i}", "text": f"query {i}"} for i in range(5)]


class Fake(Understander):
    """Answers every query; raises DailyLimitReached after `quota` calls."""

    def __init__(self, quota: int | None = None) -> None:
        self.quota = quota
        self.texts: list[str] = []
        self.feedback: list[str | None] = []

    async def predict(self, text: str, feedback: str | None = None) -> Prediction:
        if self.quota is not None and len(self.texts) >= self.quota:
            raise DailyLimitReached("groq", "1000/1000 requests today")
        self.texts.append(text)
        self.feedback.append(feedback)
        return Prediction(LABEL, True, "{}", 1.0, 10, 5)


async def test_run_resumes_after_a_daily_stop(tmp_path: Path) -> None:
    out = tmp_path / "gpt_oss_val.jsonl"
    day1 = Fake(quota=2)
    first = await run_predictions(day1, RECORDS, out)
    assert (first.written, first.skipped, first.complete) == (2, 0, False)
    assert first.stopped is not None and "daily limit" in first.stopped
    assert [r["id"] for r in read_predictions(out)] == ["q0", "q1"]

    with out.open("a", encoding="utf-8") as f:  # the process was killed mid-write
        f.write('{"id": "q2", "predi')

    day2 = Fake()
    second = await run_predictions(day2, RECORDS, out)
    assert (second.written, second.skipped, second.complete) == (3, 2, True)
    assert day2.texts == ["query 2", "query 3", "query 4"]  # nothing sent twice
    ids = [r["id"] for r in read_predictions(out)]
    assert ids == ["q0", "q1", "q2", "q3", "q4"]

    third = await run_predictions(Fake(), RECORDS, out)  # already complete: nothing to do
    assert (third.written, third.skipped, third.complete) == (0, 5, True)


async def test_benchmark_runs_never_send_the_retry_prompt(tmp_path: Path) -> None:
    fake = Fake()
    await run_predictions(fake, RECORDS, tmp_path / "p.jsonl")
    assert fake.feedback == [None] * len(RECORDS)


def _identity(**changes: Any) -> dict[str, Any]:
    base = {
        "contender": "gpt_oss",
        "data": "val.jsonl",
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
        "reasoning_effort": "low",
        "prompt_sha256": "abc",
    }
    return {**base, **changes}


def test_resume_refuses_a_different_setup(tmp_path: Path) -> None:
    out = tmp_path / "gpt_oss_val.jsonl"
    check_resumable(out, _identity())  # nothing written yet
    out.write_text('{"id": "q0"}\n', encoding="utf-8")
    with pytest.raises(RunMismatchError, match="without"):
        check_resumable(out, _identity())
    meta_path(out).write_text(json.dumps({**_identity(), "status": "stopped"}), encoding="utf-8")
    check_resumable(out, _identity())  # same identity: resume allowed
    with pytest.raises(RunMismatchError, match="reasoning_effort"):
        check_resumable(out, _identity(reasoning_effort="medium"))
    with pytest.raises(RunMismatchError, match="prompt_sha256"):
        check_resumable(out, _identity(prompt_sha256="changed"))
    with pytest.raises(RunMismatchError, match="output_mode"):
        check_resumable(out, _identity(output_mode="json_schema_strict"))
    with pytest.raises(RunMismatchError, match="decoding_schema_sha256"):
        check_resumable(out, _identity(decoding_schema_sha256="changed"))
