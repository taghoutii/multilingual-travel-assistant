"""API call log (fields, daily usage) and resumable JSONL helpers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from travel_agent.core.api_log import API_LOG_FIELDS, ApiCallLog, usage_since
from travel_agent.core.jsonl import append_jsonl, completed_ids, iter_jsonl, read_jsonl, repair_tail


def test_call_log_writes_every_field(tmp_path: Path) -> None:
    log = ApiCallLog.for_run("gpt_oss_val", tmp_path)
    log.write(provider="groq", model="m", input_tokens=10, output_tokens=5, attempts=1, status="ok")
    (row,) = [json.loads(line) for line in log.path.read_text("utf-8").splitlines()]
    assert tuple(row) == API_LOG_FIELDS
    assert row["run"] == "gpt_oss_val"
    assert datetime.fromisoformat(row["timestamp"]).tzinfo is not None
    with pytest.raises(ValueError, match="unknown"):
        log.write(cost=1.0)


def test_usage_since_sums_all_runs_of_the_day(tmp_path: Path) -> None:
    for run in ("a", "b"):
        log = ApiCallLog.for_run(run, tmp_path)
        log.write(provider="groq", input_tokens=100, output_tokens=20, attempts=2, status="ok")
        log.write(provider="gemini", input_tokens=7, output_tokens=1, attempts=1, status="ok")
    old = ApiCallLog.for_run("old", tmp_path)
    old.write(timestamp="2026-12-03T23:00:00+00:00", provider="groq", input_tokens=999)
    (tmp_path / "a.jsonl").open("a", encoding="utf-8").write('{"timestamp": "2026-12')  # cut line
    usage = usage_since(tmp_path, "groq", datetime(2026, 12, 4, tzinfo=UTC))
    assert (usage.requests, usage.tokens) == (4, 240)


def test_repair_tail_drops_a_cut_last_line(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    append_jsonl(path, {"id": "a"})
    with path.open("a", encoding="utf-8") as f:
        f.write('{"id": "b", "predic')
    assert repair_tail(path) > 0
    assert completed_ids(path) == {"a"}
    assert path.read_text("utf-8") == '{"id": "a"}\n'


def test_repair_tail_drops_invalid_json_line(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text('{"id": "a"}\n{"id": \n', encoding="utf-8")
    assert completed_ids(path) == {"a"}


def test_completed_ids_of_missing_file(tmp_path: Path) -> None:
    assert completed_ids(tmp_path / "none.jsonl") == set()


def test_read_jsonl_skips_blank_lines_and_applies_limit(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    path.write_text('{"id": "a"}\n\n{"id": "b"}\n{"id": "c"}\n', encoding="utf-8")
    assert [r["id"] for r in read_jsonl(path)] == ["a", "b", "c"]
    assert [r["id"] for r in read_jsonl(path, limit=2)] == ["a", "b"]


def test_bad_lines_raise_or_are_collected(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    path.write_text('{"id": "a"}\n{not json\n[1]\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"d.jsonl line 2"):
        read_jsonl(path)
    bad: list[tuple[int, str]] = []
    assert [n for n, _ in iter_jsonl(path, bad)] == [1]
    assert [n for n, _ in bad] == [2, 3] and bad[1][1] == "not an object"
