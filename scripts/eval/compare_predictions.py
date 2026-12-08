"""Compare two prediction files of the same queries (e.g. the GGUF vs the fp16 LoRA).

    uv run python scripts/eval/compare_predictions.py --data data/synthetic/val.jsonl \\
        --reference outputs/predictions/qwen_lora_val.jsonl \\
        --candidate outputs/predictions/qwen_gguf_q8_0_val.jsonl

Scores both files with the benchmark's scorer (benchmark_metrics.score_query, eval reference
date from settings.yaml) on the in-scope records of --data, and reports:
- agreement: share of queries with the identical parse (same requests, subcategories and raw
  slot values), and with the same subcategory set;
- every benchmark metric for both, and the paired difference candidate - reference with its
  bootstrap 95% CI (same resampled queries, seeded);
- latency p50/p95 of each file.
Writes outputs/compare/<candidate>_vs_<reference>.json and prints a markdown summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from travel_agent.core.config import PROJECT_ROOT, get_settings
from travel_agent.core.jsonl import read_jsonl
from travel_agent.core.schemas import ParsedQuery
from travel_agent.core.taxonomy import read_subcategory_names
from travel_agent.eval.benchmark_metrics import (
    METRICS,
    ScoreTable,
    bootstrap_indices,
    estimate,
    paired_difference,
    score_query,
)
from travel_agent.eval.gate_metrics import percentile
from travel_agent.normalization.lookups import get_lookups
from travel_agent.understanding.base import read_predictions

OUT_DIR = PROJECT_ROOT / "outputs" / "compare"


def aligned(path: Path, ids: list[str]) -> list[dict[str, Any]]:
    by_id = {r["id"]: r for r in read_predictions(path)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        sys.exit(f"{path.name}: {len(missing)} ids missing, e.g. {missing[:3]}")
    return [by_id[i] for i in ids]


def label_set(prediction: dict[str, Any] | None) -> frozenset[str] | None:
    return (
        None if prediction is None else frozenset(q["subcategory"] for q in prediction["requests"])
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()

    settings = get_settings()
    lookups = get_lookups()
    labels = read_subcategory_names()
    records = [r for r in read_jsonl(args.data) if r["in_scope"]]
    ids = [r["id"] for r in records]
    golds = [ParsedQuery.model_validate(r["label"]) for r in records]
    rows = {
        name: aligned(path, ids)
        for name, path in (("reference", args.reference), ("candidate", args.candidate))
    }

    tables = {}
    for name, preds in rows.items():
        scores = [
            score_query(
                gold,
                ParsedQuery.model_validate(row["prediction"]) if row["prediction"] else None,
                rec["lang"],
                settings.eval_reference_date,
                lookups,
            )
            for rec, gold, row in zip(records, golds, preds, strict=True)
        ]
        tables[name] = ScoreTable(scores, labels)

    ref_rows, cand_rows = rows["reference"], rows["candidate"]
    same_parse = [
        a["prediction"] == b["prediction"] for a, b in zip(ref_rows, cand_rows, strict=True)
    ]
    same_set = [
        label_set(a["prediction"]) == label_set(b["prediction"])
        for a, b in zip(ref_rows, cand_rows, strict=True)
    ]
    idx = np.arange(len(records))
    draws = bootstrap_indices(idx, args.resamples, settings.seed)
    metrics = {}
    for m, metric in METRICS.items():
        metrics[m] = {
            "reference": asdict(estimate(metric, tables["reference"], idx, draws)),
            "candidate": asdict(estimate(metric, tables["candidate"], idx, draws)),
            # paired_difference(a, b) = a - b on the same resampled queries
            "candidate_minus_reference": asdict(
                paired_difference(metric, tables["candidate"], tables["reference"], idx, draws)
            ),
        }
    latency = {
        name: {
            "p50_ms": percentile([r["latency_ms"] for r in preds], 50),
            "p95_ms": percentile([r["latency_ms"] for r in preds], 95),
        }
        for name, preds in rows.items()
    }
    identical, same_sets = float(np.mean(same_parse)), float(np.mean(same_set))
    result = {
        "data": str(args.data),
        "reference": str(args.reference),
        "candidate": str(args.candidate),
        "n": len(records),
        "identical_parse": identical,
        "same_subcategory_set": same_sets,
        "differing_ids": [i for i, same in zip(ids, same_parse, strict=True) if not same],
        "metrics": metrics,
        "latency": latency,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.candidate.stem}_vs_{args.reference.stem}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"n = {len(records)}; identical parse {100 * identical:.1f}%, "
        f"same subcategory set {100 * same_sets:.1f}%\n"
    )
    print("| Metric (%) | reference | candidate | candidate - reference [95% CI] |")
    print("|---|---|---|---|")
    for m, block in metrics.items():
        r, c, d = (block[k] for k in ("reference", "candidate", "candidate_minus_reference"))
        print(
            f"| {m} | {100 * r['value']:.1f} | {100 * c['value']:.1f} | "
            f"{100 * d['value']:+.1f} [{100 * d['low']:+.1f}, {100 * d['high']:+.1f}] |"
        )
    for name, lat in latency.items():
        print(f"\nlatency {name}: p50 {lat['p50_ms']:.0f} ms, p95 {lat['p95_ms']:.0f} ms", end="")
    print(f"\n\nwrote {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
