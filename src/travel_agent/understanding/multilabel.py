"""Multi-label decisions for the XLM-R contender (numpy only, so it is testable without torch).

A query's subcategory set = labels whose sigmoid probability is >= threshold. Every in-scope
query has at least one request, so an empty set falls back to the most probable label, and at
most `max_labels` labels are kept (most probable first).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def decide(probs: np.ndarray, threshold: float, max_labels: int) -> list[list[int]]:
    """Label indices per row, most probable first."""
    out: list[list[int]] = []
    for row in np.atleast_2d(probs):
        order = [int(i) for i in np.argsort(-row, kind="stable")]
        chosen = [i for i in order if row[i] >= threshold][:max_labels]
        out.append(chosen or order[:1])
    return out


def set_f1(predicted: Sequence[set[int]], gold: Sequence[set[int]]) -> tuple[float, float]:
    """(micro F1 over label sets, exact-set-match rate)."""
    tp = sum(len(p & g) for p, g in zip(predicted, gold, strict=True))
    n_pred = sum(len(p) for p in predicted)
    n_gold = sum(len(g) for g in gold)
    f1 = 2 * tp / (n_pred + n_gold) if n_pred + n_gold else 0.0
    exact = sum(p == g for p, g in zip(predicted, gold, strict=True)) / max(1, len(gold))
    return f1, exact


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    micro_f1: float
    exact_match: float
    grid: list[tuple[float, float, float]]  # (threshold, micro F1, exact match)


def tune_threshold(
    probs: np.ndarray, gold: Sequence[set[int]], grid: Sequence[float], max_labels: int
) -> ThresholdChoice:
    """Best micro F1 on validation; ties -> exact match, then the threshold closest to 0.5."""
    rows = []
    for t in grid:
        predicted = [set(labels) for labels in decide(probs, t, max_labels)]
        f1, exact = set_f1(predicted, gold)
        rows.append((float(t), f1, exact))
    best = max(rows, key=lambda r: (round(r[1], 9), round(r[2], 9), -abs(r[0] - 0.5)))
    return ThresholdChoice(best[0], best[1], best[2], rows)
