"""Score the model A contenders on the test set (section 7) from their prediction files.

    uv run python scripts/eval/run_benchmark.py

Reads data/test/<data> (in-scope records) and outputs/predictions/<contender>_<data stem>.jsonl
for each contender. Every metric gets a paired bootstrap 95% CI (seeded,
the same resampled queries for every contender), overall, per source and per language, plus
the difference to the best contender on that metric (serving variants such as the GGUF are
compared but never picked as the best). XLM-R is scored on subcategories only.
Latency p50/p95 comes from the prediction files.

Writes outputs/benchmark/results.json, outputs/benchmark/tables.md (the tables for
reports/benchmark.md) and outputs/benchmark/errors_<contender>.jsonl (queries with any error).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from travel_agent.core.config import PROJECT_ROOT, get_settings
from travel_agent.core.jsonl import read_jsonl
from travel_agent.core.schemas import ParsedQuery
from travel_agent.core.taxonomy import read_subcategory_names
from travel_agent.eval.benchmark_metrics import (
    LOWER_IS_BETTER,
    METRICS,
    SUBCATEGORY_METRICS,
    Estimate,
    QueryScore,
    ScoreTable,
    bootstrap_indices,
    estimate,
    paired_difference,
    score_query,
)
from travel_agent.eval.gate_metrics import percentile
from travel_agent.normalization.lookups import get_lookups
from travel_agent.understanding.base import read_predictions

CONTENDERS = (
    "xlmr",
    "qwen_prompted",
    "qwen_lora",
    "gpt_oss",
    "qwen_gguf_q4_k_m",
    "qwen_gguf_q8_0",
)
NAMES = {
    "xlmr": "XLM-R base (multi-label)",
    "qwen_prompted": "Qwen3-1.7B prompted",
    "qwen_lora": "Qwen3-1.7B + LoRA",
    "gpt_oss": "gpt-oss-120b (Groq)",
    "qwen_gguf_q4_k_m": "Qwen + LoRA, Q4_K_M on CPU",
    "qwen_gguf_q8_0": "Q8_0 on CPU",
}
# Serving variants of a contender: scored and compared, never picked as the best on a metric, so
# adding one leaves every other contender's numbers and differences unchanged.
VARIANTS = frozenset({"qwen_gguf_q4_k_m", "qwen_gguf_q8_0"})
ENCODER_ONLY = frozenset({"xlmr"})
PRED_DIR = PROJECT_ROOT / "outputs" / "predictions"
OUT_DIR = PROJECT_ROOT / "outputs" / "benchmark"

MAIN_METRICS = (
    "micro_f1",
    "macro_f1",
    "exact_set",
    "entity_f1",
    "count_acc",
    "multi_structure",
    "full_parse",
    "invalid_rate",
)
GROUP_METRICS = ("micro_f1", "macro_f1", "exact_set", "entity_f1", "full_parse")
LABELS = {
    "micro_f1": "Subcat. micro F1",
    "macro_f1": "Subcat. macro F1",
    "exact_set": "Exact set match",
    "entity_p": "Slot precision",
    "entity_r": "Slot recall",
    "entity_f1": "Slot F1",
    "count_acc": "Request count acc.",
    "multi_structure": "Multi-request structure",
    "full_parse": "Full parse exact",
    "invalid_rate": "Invalid output",
}


def load_predictions(contender: str, stem: str) -> list[dict[str, Any]]:
    return list(read_predictions(PRED_DIR / f"{contender}_{stem}.jsonl"))


def check_alignment(contender: str, rows: list[dict[str, Any]], ids: list[str]) -> None:
    got = [r["id"] for r in rows]
    if sorted(got) != sorted(ids) or len(set(got)) != len(got):
        missing = sorted(set(ids) - set(got))[:5]
        extra = sorted(set(got) - set(ids))[:5]
        sys.exit(
            f"{contender}: predictions do not match the test ids (missing {missing}, extra {extra})"
        )


def fmt(e: Estimate, pct: bool = True) -> str:
    if not np.isfinite(e.value):
        return "n/a"
    k = 100 if pct else 1
    return f"{k * e.value:.1f} [{k * e.low:.1f}, {k * e.high:.1f}]"


def fmt_diff(e: Estimate) -> str:
    if not np.isfinite(e.value):
        return "n/a"
    star = "" if e.low <= 0 <= e.high else " *"
    return f"{100 * e.value:+.1f} [{100 * e.low:+.1f}, {100 * e.high:+.1f}]{star}"


def applicable(contender: str, metric: str) -> bool:
    return contender not in ENCODER_ONLY or metric in SUBCATEGORY_METRICS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="generated_validated.jsonl")
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()

    settings = get_settings()
    ref: date = settings.eval_reference_date
    lookups = get_lookups()
    labels = read_subcategory_names()
    stem = Path(args.data).stem

    records = [r for r in read_jsonl(PROJECT_ROOT / "data" / "test" / args.data) if r["in_scope"]]
    ids = [r["id"] for r in records]
    golds = [ParsedQuery.model_validate(r["label"]) for r in records]

    tables: dict[str, ScoreTable] = {}
    scores: dict[str, list[QueryScore]] = {}
    preds: dict[str, list[dict[str, Any]]] = {}
    for c in CONTENDERS:
        rows = load_predictions(c, stem)
        check_alignment(c, rows, ids)
        by_id = {r["id"]: r for r in rows}
        rows = [by_id[i] for i in ids]
        qs = []
        for rec, gold, row in zip(records, golds, rows, strict=True):
            pred = ParsedQuery.model_validate(row["prediction"]) if row["prediction"] else None
            qs.append(
                score_query(
                    gold, pred, rec["lang"], ref, lookups, with_entities=c not in ENCODER_ONLY
                )
            )
        scores[c], preds[c] = qs, rows
        tables[c] = ScoreTable(qs, labels)

    all_idx = np.arange(len(records))
    groups: dict[str, dict[str, np.ndarray]] = {
        "overall": {"all": all_idx},
        "source": {},
        "lang": {},
    }
    for key in ("source", "lang"):
        for value in sorted({r[key] for r in records}):
            groups[key][value] = np.array([i for i, r in enumerate(records) if r[key] == value])

    results: dict[str, Any] = {"n": len(records), "resamples": args.resamples, "groups": {}}
    for gkey, members in groups.items():
        for gname, idx in members.items():
            draws = bootstrap_indices(idx, args.resamples, settings.seed)
            block: dict[str, Any] = {"n": len(idx), "metrics": {}}
            for m in METRICS:
                ests = {
                    c: estimate(METRICS[m], tables[c], idx, draws)
                    for c in CONTENDERS
                    if applicable(c, m)
                }
                pick = min if m in LOWER_IS_BETTER else max
                ranked = [c for c in ests if c not in VARIANTS]
                best = pick(ranked, key=lambda c, ests=ests: ests[c].value)  # type: ignore[misc]
                diffs = {
                    c: paired_difference(METRICS[m], tables[c], tables[best], idx, draws)
                    for c in ests
                    if c != best
                }
                block["metrics"][m] = {
                    "best": best,
                    "estimates": {c: asdict(e) for c, e in ests.items()},
                    "diff_vs_best": {c: asdict(e) for c, e in diffs.items()},
                }
            results["groups"][f"{gkey}:{gname}"] = block

    # latency, per-field and per-subcategory breakdowns
    results["latency"] = {}
    for c in CONTENDERS:
        lat = [r["latency_ms"] for r in preds[c]]
        results["latency"][c] = {"p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95)}
    results["per_field"] = {}
    for c in CONTENDERS:
        if c in ENCODER_ONLY:
            continue
        agg: dict[str, list[int]] = {}
        for s in scores[c]:
            for name, fc in s.fields.items():
                counts = agg.setdefault(name, [0, 0, 0])
                counts[0] += fc.tp
                counts[1] += fc.fp
                counts[2] += fc.fn
        results["per_field"][c] = agg
    results["per_subcategory_f1"] = {}
    for c in CONTENDERS:
        t = tables[c]
        tp, fp, fn = t.tp.sum(0), t.fp.sum(0), t.fn.sum(0)
        results["per_subcategory_f1"][c] = {
            lab: float(2 * tp[i] / (2 * tp[i] + fp[i] + fn[i])) if (tp[i] + fp[i] + fn[i]) else None
            for i, lab in enumerate(labels)
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), "utf-8")
    for c in CONTENDERS:
        with (OUT_DIR / f"errors_{c}.jsonl").open("w", encoding="utf-8") as fh:
            for rec, s, row in zip(records, scores[c], preds[c], strict=True):
                wrong = (
                    not s.full_match if c not in ENCODER_ONLY else s.pred_labels != s.gold_labels
                )
                if wrong:
                    bad = {k: asdict(v) for k, v in s.fields.items() if v.fp or v.fn}
                    out = {
                        "id": rec["id"],
                        "lang": rec["lang"],
                        "text": rec["text"],
                        "gold": rec["label"],
                        "prediction": row["prediction"],
                        "error": row["error"],
                        "wrong_fields": bad,
                    }
                    fh.write(json.dumps(out, ensure_ascii=False) + "\n")

    md = render_tables(results)
    (OUT_DIR / "tables.md").write_text(md, "utf-8")
    print(md)
    return 0


def render_tables(results: dict[str, Any]) -> str:
    lines: list[str] = []
    overall = results["groups"]["overall:all"]["metrics"]
    lines.append(
        f"## Main table (n = {results['n']}, 95% paired bootstrap CI, "
        f"{results['resamples']} resamples)\n"
    )
    lines.append("| Metric | " + " | ".join(NAMES[c] for c in CONTENDERS) + " |")
    lines.append("|---" * (len(CONTENDERS) + 1) + "|")
    for m in MAIN_METRICS:
        cells = []
        for c in CONTENDERS:
            est = overall[m]["estimates"].get(c)
            if est is None:
                cells.append("n/a")
                continue
            cell = fmt(Estimate(**est))
            cells.append(f"**{cell}**" if overall[m]["best"] == c else cell)
        lines.append(f"| {LABELS[m]} (%) | " + " | ".join(cells) + " |")
    lat = results["latency"]
    lines.append(
        "| Latency p50 / p95 (ms) | "
        + " | ".join(f"{lat[c]['p50_ms']:.0f} / {lat[c]['p95_ms']:.0f}" for c in CONTENDERS)
        + " |"
    )

    lines.append(
        "\n## Difference to the best contender "
        "(percentage points, 95% paired CI; * = CI excludes 0)\n"
    )
    lines.append("| Metric | best | " + " | ".join(NAMES[c] for c in CONTENDERS) + " |")
    lines.append("|---" * (len(CONTENDERS) + 2) + "|")
    for m in MAIN_METRICS:
        best = overall[m]["best"]
        cells = []
        for c in CONTENDERS:
            if c == best:
                cells.append("(best)")
            elif c in overall[m]["diff_vs_best"]:
                cells.append(fmt_diff(Estimate(**overall[m]["diff_vs_best"][c])))
            else:
                cells.append("n/a")
        lines.append(f"| {LABELS[m]} | {NAMES[best]} | " + " | ".join(cells) + " |")

    for gkey, title in (("lang", "Per language"),):
        lines.append(f"\n## {title}\n")
        lines.append(f"| {gkey} | n | Metric | " + " | ".join(NAMES[c] for c in CONTENDERS) + " |")
        lines.append("|---" * (len(CONTENDERS) + 3) + "|")
        for name, block in results["groups"].items():
            if not name.startswith(gkey + ":"):
                continue
            for m in GROUP_METRICS:
                ms = block["metrics"][m]
                cells = []
                for c in CONTENDERS:
                    est = ms["estimates"].get(c)
                    cell = fmt(Estimate(**est)) if est else "n/a"
                    cells.append(f"**{cell}**" if est and ms["best"] == c else cell)
                lines.append(
                    f"| {name.split(':', 1)[1]} | {block['n']} | {LABELS[m]} | "
                    + " | ".join(cells)
                    + " |"
                )

    lines.append("\n## Slot F1 per field (count-based, no CI)\n")
    gen = [c for c in CONTENDERS if c in results["per_field"]]
    lines.append("| Field | gold count | " + " | ".join(NAMES[c] for c in gen) + " |")
    lines.append("|---" * (len(gen) + 2) + "|")
    fields = sorted({f for c in gen for f in results["per_field"][c]})
    for f in fields:
        cells = []
        gold_n = None
        for c in gen:
            tp, fp, fn = results["per_field"][c].get(f, [0, 0, 0])
            gold_n = tp + fn
            d = 2 * tp + fp + fn
            cells.append(f"{100 * 2 * tp / d:.1f}" if d else "n/a")
        lines.append(f"| {f} | {gold_n} | " + " | ".join(cells) + " |")

    lines.append("\n## Subcategory F1 per class (count-based, no CI)\n")
    lines.append("| Subcategory | " + " | ".join(NAMES[c] for c in CONTENDERS) + " |")
    lines.append("|---" * (len(CONTENDERS) + 1) + "|")
    for lab in results["per_subcategory_f1"][CONTENDERS[0]]:
        cells = []
        for c in CONTENDERS:
            v = results["per_subcategory_f1"][c][lab]
            cells.append("n/a" if v is None else f"{100 * v:.1f}")
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
