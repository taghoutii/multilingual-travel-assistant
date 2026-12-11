"""The offline steps of scripts/eval/run_generation_eval.py on a small stored run."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from travel_agent.core.config import PROJECT_ROOT, get_settings
from travel_agent.core.jsonl import append_jsonl, read_jsonl
from travel_agent.eval.generation_set import EvalItem

SCRIPT = PROJECT_ROOT / "scripts" / "eval" / "run_generation_eval.py"


@pytest.fixture
def script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_generation_eval", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("ANSWERS", "CHECKS", "FAILURES", "RAGAS", "SHEET", "RUN_META", "EVAL_SET"):
        monkeypatch.setattr(module, name, tmp_path / getattr(module, name).name)
    monkeypatch.setattr(module, "OUT", tmp_path)
    monkeypatch.setattr(module, "_fasttext_language", lambda: lambda text: "en")
    return module


def _answer(i: int, answer: str, status: str = "ok", kind: str | None = None) -> dict[str, Any]:
    return {
        "id": f"q{i}" + (f"#{kind}" if kind else ""),
        "test_id": f"q{i}",
        "lang": "en",
        "text": "weather in Rome",
        "inject_kind": kind,
        "inject_handler": "weather" if kind else None,
        "out_of_catalog": False,
        "used_llm": True,
        "stopped_at": None,
        "injection_applied": kind is not None,
        "answer": answer,
        "handler_results": [
            {
                "subcategory": "weather",
                "status": status,
                "source": "s",
                "missing_slots": [],
                "data": {"t": 13} if status == "ok" else {},
            }
        ],
    }


def test_check_sheet_agreement_summary(script: ModuleType, tmp_path: Path) -> None:
    rows = [_answer(i, "Rome: 13 C.") for i in range(29)]
    rows.append(_answer(29, "Rome: 40 C."))  # ungrounded number
    rows.append(_answer(30, "Rome: sunny.", "unavailable", "unavailable"))  # not honest
    rows.append({**_answer(31, "Template"), "used_llm": False, "stopped_at": "dialogue_state"})
    for row in rows:
        append_jsonl(script.ANSWERS, row)

    assert script.main(["check"]) == 0
    failures = read_jsonl(script.FAILURES)
    assert {(f["id"], f["check"]) for f in failures} == {
        ("q29", "numeric"),
        ("q30#unavailable", "honesty"),
    }
    assert all(f["answer"] and f["reason"] for f in failures)
    assert len(read_jsonl(script.CHECKS)) == 31  # the template answer is not scored

    assert script.main(["sheet"]) == 0
    with script.SHEET.open(encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    assert len(sheet) == get_settings().generation_eval.calibration_size
    assert "faithfulness" not in sheet[0] and sheet[0]["faithful"] == ""
    assert script.main(["agreement"]) == 1  # empty cells
    for i, row in enumerate(sheet):
        row["faithful"] = "yes" if i % 2 else "no"
        row["scorer"] = "second_model"
    with script.SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    for row in rows[:-1]:
        append_jsonl(
            script.RAGAS,
            {
                "id": row["id"],
                "faithfulness": 1.0,
                "answer_relevancy": 0.8,
                "lang": "en",
                "inject_kind": row["inject_kind"],
            },
        )
    assert script.main(["agreement"]) == 0
    calibration = json.loads((tmp_path / "calibration.json").read_text("utf-8"))
    assert calibration["n"] == len(sheet) and 0 <= calibration["agreement"] <= 1
    assert calibration["scorer"] == "second_model"

    assert script.main(["summary"]) == 0
    results = json.loads((tmp_path / "results.json").read_text("utf-8"))
    en = results["groups"]["en queries"]
    assert en["answered_by_model_b"] == 30
    assert en["numeric"] == {"pass_rate": round(29 / 30, 3), "n": 30}
    assert results["groups"]["en injected"]["honesty"] == {"pass_rate": 0.0, "n": 1}
    assert results["groups"]["all injected"]["honesty"] == {"pass_rate": 0.0, "n": 1}
    assert results["groups"]["all answers"]["answered_by_model_b"] == 31
    assert results["groups"]["all answers"]["faithfulness"]["n"] == 31
    assert results["not_answered_by_model_b"] == {"dialogue_state": 1}
    assert (tmp_path / "tables.md").exists()


def test_self_failed(script: ModuleType) -> None:
    item = EvalItem("a#error", "a", "t", "en", "weather", "error")
    injected = [{"status": "error", "source": "handler:weather"}]
    assert not script._self_failed(item, injected)
    assert script._self_failed(item, [*injected, {"status": "error", "source": "handler:currency"}])
    plain = EvalItem("b", "b", "t", "en")
    assert script._self_failed(plain, [{"status": "error", "source": "handler:weather"}])
    assert not script._self_failed(plain, [{"status": "unavailable", "source": "x"}])


def test_ragas_skips_transient_errors_and_stops_after_three(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import httpx2
    import openai

    from travel_agent.core import embeddings
    from travel_agent.eval import ragas_eval

    def overloaded() -> openai.InternalServerError:
        response = httpx2.Response(503, request=httpx2.Request("POST", "https://x"))
        return openai.InternalServerError("overloaded", response=response, body=None)

    outcomes: list[Any] = ["ok", overloaded(), "ok", overloaded(), overloaded(), overloaded(), "ok"]

    class FakeScorer:
        def __init__(self, *args: Any) -> None: ...

        async def score(self, row: dict[str, Any], metrics: Any = None) -> dict[str, Any]:
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return {"id": row["id"], "faithfulness": 1.0, "answer_relevancy": 1.0, "error": None}

    class FakeJudge:
        effort = "minimal"

    monkeypatch.setattr(
        ragas_eval.Judge, "from_settings", classmethod(lambda cls, **k: FakeJudge())
    )
    monkeypatch.setattr(ragas_eval, "RagasScorer", FakeScorer)
    monkeypatch.setattr(embeddings, "load_embedder", lambda: None)
    rows = [_answer(i, "Rome: 13 C.") for i in range(7)]
    assert asyncio.run(script._ragas(rows)) == 1  # stopped after 3 failures in a row
    assert [r["id"] for r in read_jsonl(script.RAGAS)] == ["q0", "q2"]  # failed ones not saved


def test_rescore_context_replaces_only_faithfulness(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from travel_agent.core import embeddings
    from travel_agent.eval import ragas_eval

    rows = [_answer(0, "Rome: 13 C."), _answer(1, "Rome: 13 C.")]
    contexts = ["results+topics", ragas_eval.CONTEXT_NAME]
    for row, context in zip(rows, contexts, strict=True):
        append_jsonl(script.ANSWERS, row)
        append_jsonl(
            script.RAGAS,
            {
                "id": row["id"],
                "faithfulness": 0.1,
                "answer_relevancy": 0.7,
                "error": None,
                "context": context,
            },
        )
    asked: list[tuple[str, tuple[str, ...]]] = []

    class FakeScorer:
        def __init__(self, *args: Any) -> None: ...

        async def score(self, row: dict[str, Any], metrics: Any) -> dict[str, Any]:
            asked.append((row["id"], tuple(metrics)))
            return {"id": row["id"], "faithfulness": 1.0, "error": None}

    class FakeJudge:
        effort = "minimal"

    monkeypatch.setattr(
        ragas_eval.Judge, "from_settings", classmethod(lambda cls, **k: FakeJudge())
    )
    monkeypatch.setattr(ragas_eval, "RagasScorer", FakeScorer)
    monkeypatch.setattr(embeddings, "load_embedder", lambda: None)
    assert script.main(["ragas", "--rescore-context"]) == 0
    assert asked == [("q0", ("faithfulness",))]
    lines = {r["id"]: r for r in read_jsonl(script.RAGAS)}
    assert lines["q0"]["faithfulness"] == 1.0 and lines["q0"]["faithfulness_before"] == 0.1
    assert lines["q0"]["answer_relevancy"] == 0.7
    assert lines["q0"]["context"] == ragas_eval.CONTEXT_NAME
    assert lines["q1"]["faithfulness"] == 0.1  # already scored with this context: kept
    assert script.main(["ragas", "--rescore-context"]) == 0  # nothing left
    assert len(asked) == 1
