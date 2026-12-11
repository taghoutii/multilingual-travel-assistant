"""Evaluation of model B (generation) on answers produced once and stored.

    uv run python scripts/eval/run_generation_eval.py select       # eval set (no API)
    uv run --group ml python scripts/eval/run_generation_eval.py run     # pipeline (Groq quota)
    uv run --group ml python scripts/eval/run_generation_eval.py check   # deterministic checks
    uv run --group ml --group eval python scripts/eval/run_generation_eval.py ragas  # Gemini quota
    uv run --group ml --group eval python scripts/eval/run_generation_eval.py ragas \
        --rescore-context
    uv run python scripts/eval/run_generation_eval.py sheet        # human scoring sheet
    uv run python scripts/eval/run_generation_eval.py agreement    # after the sheet is filled
    uv run python scripts/eval/run_generation_eval.py summary      # tables for the report

Everything is written to outputs/generation_eval/:
- eval_set.jsonl: the in-scope test queries (stratified, seeded) and the injected failures.
- answers.jsonl: one pipeline turn per item (fresh session), with a fixed reference date
  (run.meta.json, set at the first `run`: the run date, since the weather handler reads the
  real 5-day forecast), the answer, the handler results and the trace. Model A is the backend in
  settings.yaml (local GGUF: no quota); model B and food/attractions calls use Groq. Resumable;
  a daily limit stops the run (exit code 3) and the same command resumes it. A turn where a
  handler failed by itself (not injected) is not saved, so the next run retries it.
- checks.jsonl and check_failures.jsonl (every failed check with the answer and the reason).
- ragas.jsonl: faithfulness and answer relevancy per answer (resumable, exit code 3 likewise;
  an answer whose judge call still fails after the retries is not saved, and 3 in a row stop).
  Faithfulness context: the user's message + handler results + the topic list of model B's
  instructions (`context` field). `--rescore-context` re-scores the faithfulness of answers
  scored with another context (relevancy does not read the context and is kept).
- calibration_sheet.csv: 30 random answers to score (faithful: yes / partly / no; scorer: who
  scored them, e.g. human or second_model).
- calibration.json, results.json and tables.md.
Only turns whose answer was written by model B are scored (refusals and clarification templates
are counted apart).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import date
from typing import Any

import openai

from travel_agent.core.config import PROJECT_ROOT, get_settings
from travel_agent.core.jsonl import append_jsonl, completed_ids, read_jsonl
from travel_agent.eval.generation_set import (
    EvalItem,
    ForcedFailure,
    generation_info,
    pick_injections,
    results_from_trace,
    select_queries,
)

OUT = PROJECT_ROOT / "outputs" / "generation_eval"
TEST_FILE = PROJECT_ROOT / "data" / "test" / "generated_validated.jsonl"
EVAL_SET = OUT / "eval_set.jsonl"
ANSWERS = OUT / "answers.jsonl"
RUN_META = OUT / "run.meta.json"
CHECKS = OUT / "checks.jsonl"
FAILURES = OUT / "check_failures.jsonl"
RAGAS = OUT / "ragas.jsonl"
SHEET = OUT / "calibration_sheet.csv"
TOKENS_PER_TURN = 1_470  # model B, from the demo's API call logs (input ~1,200 + output ~270)
DAILY_LIMIT_EXIT = 3
MAX_FAILED_IN_A_ROW = 3  # judge calls that still fail after the client's retries


def cmd_select(_: argparse.Namespace) -> int:
    from travel_agent.core.taxonomy import get_taxonomy

    settings = get_settings()
    cfg = settings.generation_eval
    if EVAL_SET.exists():
        print(f"{EVAL_SET} exists: delete it to select again")
        return 1
    records = read_jsonl(TEST_FILE)
    queries = select_queries(records, cfg.n_queries, settings.seed)
    labels = {str(r["id"]): r["label"] for r in records if r.get("in_scope")}
    injected = pick_injections(
        queries, labels, get_taxonomy(), cfg.n_unavailable, cfg.n_error, settings.seed
    )
    for item in queries + injected:
        append_jsonl(EVAL_SET, item.as_dict())
    print(
        f"{len(queries)} queries {dict(Counter(q.lang for q in queries))}, "
        f"{sum(q.out_of_catalog for q in queries)} outside the catalog; "
        f"{len(injected)} injected {dict(Counter(i.inject_kind for i in injected))}"
    )
    return 0


def _reference_date() -> date:
    if RUN_META.exists():
        return date.fromisoformat(json.loads(RUN_META.read_text("utf-8"))["reference_date"])
    ref = date.today()
    OUT.mkdir(parents=True, exist_ok=True)
    RUN_META.write_text(json.dumps({"reference_date": ref.isoformat()}, indent=2), "utf-8")
    return ref


def _self_failed(item: EvalItem, results: list[dict[str, Any]]) -> bool:
    """A handler error that was not injected (service down, daily limit in a knowledge call)."""
    return any(
        r["status"] == "error"
        and not (item.inject_kind == "error" and r["source"] == f"handler:{item.inject_handler}")
        for r in results
    )


async def _run(items: list[EvalItem], ref: date) -> int:
    from travel_agent.core.api_log import ApiCallLog
    from travel_agent.pipeline.pipeline import build_pipeline

    pipeline = build_pipeline(today=lambda: ref, call_log=ApiCallLog.for_run("generation_eval"))
    real = dict(pipeline.deps.handlers)
    skipped = 0
    try:
        for n, item in enumerate(items, 1):
            handlers = dict(real)
            if item.inject_handler and item.inject_kind:
                handlers[item.inject_handler] = ForcedFailure(item.inject_handler, item.inject_kind)
            pipeline.deps.handlers = handlers
            response = await pipeline.run_turn(item.id, item.text)
            trace = [t.model_dump(mode="json") for t in response.trace]
            gen = generation_info(trace)
            if "DailyLimitReached" in str(gen.get("error", "")):
                print("daily limit reached: run the same command tomorrow to resume")
                return DAILY_LIMIT_EXIT
            results = results_from_trace(trace)
            if gen.get("error") or _self_failed(item, results):
                skipped += 1
                print(
                    f"[{n}/{len(items)}] {item.id}: failed by itself, not saved (retried next run)"
                )
                continue
            stop = next((t["stage"] for t in trace if t["status"] in ("stop", "error")), None)
            applied = item.inject_kind is not None and any(
                r["status"] == item.inject_kind for r in results
            )
            append_jsonl(
                ANSWERS,
                {
                    **item.as_dict(),
                    "reference_date": ref.isoformat(),
                    "answer": response.answer,
                    "reply_language": response.language,
                    "used_llm": bool(gen.get("used_llm")),
                    "stopped_at": stop,
                    "injection_applied": applied,
                    "handler_results": results,
                    "trace": trace,
                },
            )
            print(f"[{n}/{len(items)}] {item.id}: {stop or 'answered'}")
    finally:
        pipeline.deps.handlers = real
        await pipeline.aclose()
    print(f"done; {skipped} turns not saved")
    return 0


def cmd_run(_: argparse.Namespace) -> int:
    items = [EvalItem.from_dict(r) for r in read_jsonl(EVAL_SET)]
    done = completed_ids(ANSWERS)
    todo = [i for i in items if i.id not in done]
    ref = _reference_date()
    print(
        f"{len(todo)} turns to run (reference date {ref}); "
        f"model B estimate ~{len(todo) * TOKENS_PER_TURN:,} Groq tokens"
    )
    return asyncio.run(_run(todo, ref)) if todo else 0


def _scored(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r["used_llm"] and r["answer"]]


def _fasttext_language() -> Any:
    from travel_agent.gate.language_id import ARABIC_LABELS, fasttext_predictor

    predict = fasttext_predictor()

    def detect(text: str) -> str:
        top = predict(" ".join(text.split()))
        label = top[0][0] if top else ""
        return "ar" if label in ARABIC_LABELS else label

    return detect


def cmd_check(_: argparse.Namespace) -> int:
    from travel_agent.core.destinations import load_catalog
    from travel_agent.eval.generation_checks import known_names, run_checks

    cfg = get_settings().generation_eval
    mocks = PROJECT_ROOT / "data" / "mocks"
    names = known_names(
        load_catalog(),
        json.loads((mocks / "hotels.json").read_text("utf-8")),
        json.loads((mocks / "flights.json").read_text("utf-8")),
    )
    detect = _fasttext_language()
    for path in (CHECKS, FAILURES):
        path.unlink(missing_ok=True)
    rows = _scored(read_jsonl(ANSWERS))
    failed = 0
    for row in rows:
        results = run_checks(row, names, detect, cfg.numeric_rel_tolerance)
        append_jsonl(
            CHECKS, {"id": row["id"], "lang": row["lang"], **{c.check: c.passed for c in results}}
        )
        for c in results:
            if c.passed is False:
                failed += 1
                append_jsonl(
                    FAILURES,
                    {
                        "id": row["id"],
                        "check": c.check,
                        "reason": c.reason,
                        "lang": row["lang"],
                        "query": row["text"],
                        "answer": row["answer"],
                        "handler_results": row["handler_results"],
                    },
                )
    print(f"{len(rows)} answers checked, {failed} failed checks -> {FAILURES}")
    return 0


def _topics() -> dict[str, list[str]]:
    from travel_agent.gate.refusals import get_refusals

    return {lang: list(t.topics) for lang, t in get_refusals().off_topic.items()}


def _replace_line(path: Any, line: dict[str, Any]) -> None:
    """Rewrite a JSONL file with the line of the same id replaced."""
    lines = [line if r["id"] == line["id"] else r for r in read_jsonl(path)]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines), "utf-8")
    tmp.replace(path)


async def _ragas(rows: list[dict[str, Any]], rescore: bool = False) -> int:
    """Score rows and append them; with `rescore`, faithfulness only, replacing the stored line."""
    from travel_agent.core.api_log import ApiCallLog
    from travel_agent.core.embeddings import load_embedder
    from travel_agent.core.rate_limit import DailyLimitReached
    from travel_agent.eval.ragas_eval import CONTEXT_NAME, METRICS, Judge, RagasScorer

    cfg = get_settings().generation_eval
    judge = Judge.from_settings(call_log=ApiCallLog.for_run("ragas"))
    scorer = RagasScorer(judge, load_embedder(), cfg.relevancy_strictness, _topics())
    stored = {r["id"]: r for r in read_jsonl(RAGAS)} if rescore else {}
    metrics = ("faithfulness",) if rescore else METRICS
    failed_in_a_row = 0
    for n, row in enumerate(rows, 1):
        try:
            scores = await scorer.score(row, metrics)
        except DailyLimitReached:
            print("daily limit reached: run the same command tomorrow to resume")
            return DAILY_LIMIT_EXIT
        except openai.APIError as error:  # after the client's retries (e.g. 503 overloaded)
            failed_in_a_row += 1
            print(f"[{n}/{len(rows)}] {row['id']}: {type(error).__name__}, not saved")
            if failed_in_a_row >= MAX_FAILED_IN_A_ROW:
                print(f"{failed_in_a_row} failures in a row: stopped, run again later to resume")
                return 1
            continue
        failed_in_a_row = 0
        line = {
            **scores,
            "lang": row["lang"],
            "inject_kind": row["inject_kind"],
            "reasoning_effort": judge.effort,
            "context": CONTEXT_NAME,
        }
        if rescore:
            old = stored[row["id"]]
            line = {**old, **line, "faithfulness_before": old["faithfulness"]}
            _replace_line(RAGAS, line)
        else:
            append_jsonl(RAGAS, line)
        print(f"[{n}/{len(rows)}] {row['id']}: {scores}")
    return 0


def cmd_ragas(args: argparse.Namespace) -> int:
    if args.rescore_context:
        from travel_agent.eval.ragas_eval import CONTEXT_NAME

        stored = {r["id"]: r for r in read_jsonl(RAGAS)}
        rows = [
            r
            for r in _scored(read_jsonl(ANSWERS))
            if r["id"] in stored and stored[r["id"]].get("context") != CONTEXT_NAME
        ]
        print(f"{len(rows)} answers to re-score (faithfulness), ~{2 * len(rows)} judge requests")
        return asyncio.run(_ragas(rows, rescore=True)) if rows else 0
    done = completed_ids(RAGAS)
    rows = [r for r in _scored(read_jsonl(ANSWERS)) if r["id"] not in done]
    print(f"{len(rows)} answers to score, ~{3 * len(rows)} judge requests")
    return asyncio.run(_ragas(rows)) if rows else 0


def cmd_sheet(_: argparse.Namespace) -> int:
    from travel_agent.eval.ragas_eval import context_for

    settings = get_settings()
    if SHEET.exists():
        print(f"{SHEET} exists: delete it to draw again")
        return 1
    rows = _scored(read_jsonl(ANSWERS))
    sample = random.Random(settings.seed).sample(rows, settings.generation_eval.calibration_size)
    with SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "lang", "query", "handler_data", "answer", "faithful", "scorer"])
        for r in sample:
            writer.writerow(
                [
                    r["id"],
                    r["lang"],
                    r["text"],
                    context_for(r["handler_results"]),
                    r["answer"],
                    "",
                    "",
                ]
            )
    print(f"{SHEET}: fill `faithful` with yes / partly / no and `scorer` (e.g. human)")
    return 0


def cmd_agreement(_: argparse.Namespace) -> int:
    from dataclasses import asdict

    from travel_agent.eval.calibration import agreement

    low, high = get_settings().generation_eval.faithful_bins
    with SHEET.open(encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    human = {r["id"]: r["faithful"].strip().lower() for r in sheet}
    scorers = sorted({(r.get("scorer") or "").strip() or "unknown" for r in sheet})
    if any(not label for label in human.values()):
        print("the sheet has empty `faithful` cells")
        return 1
    if not RAGAS.exists():
        print(f"{RAGAS} not found: run the `ragas` step first")
        return 1
    scores = {r["id"]: r["faithfulness"] for r in read_jsonl(RAGAS)}
    ids = [i for i in human if scores.get(i) is not None]
    result = agreement([scores[i] for i in ids], [human[i] for i in ids], low, high)
    out = {
        **asdict(result),
        "bins": [low, high],
        "n_without_ragas": len(human) - len(ids),
        "scorer": ", ".join(scorers),
    }
    (OUT / "calibration.json").write_text(json.dumps(out, indent=2), "utf-8")
    print(json.dumps(out, indent=2))
    return 0


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def cmd_summary(_: argparse.Namespace) -> int:
    from travel_agent.eval.generation_checks import CHECKS as CHECK_NAMES

    answers = read_jsonl(ANSWERS)
    checks = read_jsonl(CHECKS)
    ragas = read_jsonl(RAGAS) if RAGAS.exists() else []
    groups: dict[str, list[str]] = defaultdict(list)
    for answer in answers:
        kind = "injected" if answer["inject_kind"] else "queries"
        for group in (f"{answer['lang']} {kind}", f"all {kind}", "all answers"):
            groups[group].append(answer["id"])
    by_id_checks = {c["id"]: c for c in checks}
    by_id_ragas = {r["id"]: r for r in ragas}
    table: dict[str, dict[str, Any]] = {}
    order = [f"{lang} {kind}" for lang in ("fr", "en", "ar") for kind in ("queries", "injected")]
    for group in [*order, "all queries", "all injected", "all answers"]:
        ids = groups.get(group, [])
        row: dict[str, Any] = {"turns": len(ids), "answered_by_model_b": 0}
        scored = [by_id_checks[i] for i in ids if i in by_id_checks]
        row["answered_by_model_b"] = len(scored)
        for name in CHECK_NAMES:
            applicable = [c[name] for c in scored if c[name] is not None]
            row[name] = {"pass_rate": _mean([float(v) for v in applicable]), "n": len(applicable)}
        for metric in ("faithfulness", "answer_relevancy"):
            vals = [
                by_id_ragas[i][metric]
                for i in ids
                if i in by_id_ragas and by_id_ragas[i][metric] is not None
            ]
            row[metric] = {"mean": _mean(vals), "n": len(vals)}
        table[group] = row
    stops = Counter(r["stopped_at"] for r in answers if not r["used_llm"])
    applied = sum(r["injection_applied"] for r in answers if r["inject_kind"])
    out = {
        "groups": table,
        "not_answered_by_model_b": dict(stops),
        "injections_applied": applied,
        "injections": sum(1 for r in answers if r["inject_kind"]),
    }
    (OUT / "results.json").write_text(json.dumps(out, indent=2), "utf-8")
    cols = [*CHECK_NAMES, "faithfulness", "answer_relevancy"]
    lines = ["| Group | Answers | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for group, row in table.items():
        cells = []
        for name in cols:
            cell = row[name]
            value = cell.get("pass_rate", cell.get("mean"))
            cells.append("n/a" if value is None else f"{value:.3f} (n={cell['n']})")
        lines.append(f"| {group} | {row['answered_by_model_b']} | " + " | ".join(cells) + " |")
    (OUT / "tables.md").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines))
    print(json.dumps({k: v for k, v in out.items() if k != "groups"}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "run", "check", "ragas", "sheet", "agreement", "summary"):
        command = sub.add_parser(name)
        if name == "ragas":
            command.add_argument(
                "--rescore-context",
                action="store_true",
                help="re-score faithfulness of answers scored with another context",
            )
    args = parser.parse_args(argv)
    handler = {
        "select": cmd_select,
        "run": cmd_run,
        "check": cmd_check,
        "ragas": cmd_ragas,
        "sheet": cmd_sheet,
        "agreement": cmd_agreement,
        "summary": cmd_summary,
    }[args.command]
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
