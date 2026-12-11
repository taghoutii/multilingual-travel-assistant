"""Agreement between RAGAS faithfulness and human scores (yes / partly / no).

RAGAS faithfulness (0..1) is binned with fixed cut-offs chosen before the human scoring:
below `low` -> no, below `high` -> partly, else yes. Reported: percentage agreement on the
three bins, and Spearman's rank correlation between the raw RAGAS score and the human label
(no = 0, partly = 1, yes = 2; average ranks for ties).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

LABELS = ("no", "partly", "yes")
ORDINAL = {label: i for i, label in enumerate(LABELS)}


def bin_score(score: float, low: float, high: float) -> str:
    if score < low:
        return "no"
    return "partly" if score < high else "yes"


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rho (Pearson correlation of average ranks); nan if either side is constant."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("need two sequences of the same length >= 2")
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else math.nan


@dataclass(frozen=True)
class Agreement:
    n: int
    agreement: float  # share of items whose binned RAGAS score equals the human label
    spearman: float
    confusion: dict[str, dict[str, int]]  # human label -> binned RAGAS label -> count


def agreement(
    ragas_scores: Sequence[float], human: Sequence[str], low: float, high: float
) -> Agreement:
    if len(ragas_scores) != len(human):
        raise ValueError("one human label per RAGAS score")
    unknown = sorted(set(human) - set(LABELS))
    if unknown:
        raise ValueError(f"human labels must be yes / partly / no, got {unknown}")
    binned = [bin_score(s, low, high) for s in ragas_scores]
    confusion = {h: {r: 0 for r in LABELS} for h in LABELS}
    for h, r in zip(human, binned, strict=True):
        confusion[h][r] += 1
    same = sum(h == r for h, r in zip(human, binned, strict=True))
    return Agreement(
        n=len(human),
        agreement=same / len(human),
        spearman=spearman(list(ragas_scores), [float(ORDINAL[h]) for h in human]),
        confusion=confusion,
    )
