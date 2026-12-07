"""Benchmark metrics for model A (section 7): subcategory sets, entities, splitting, validity, and
paired bootstrap confidence intervals.

Each query is scored once into a `QueryScore` (counts only); every metric is then an aggregate
over a list of query indices, so the bootstrap resamples indices and recomputes the aggregates.

Conventions:
- An invalid output (prediction null) predicts nothing: no labels, no requests, no entities.
- Subcategories are compared as label **sets** per query.
- Entities are compared per field after normalization. Predicted and gold requests are paired
  within the same subcategory (the pairing with the most matching fields when a subcategory
  occurs more than once); fields of unpaired requests count as false positives / negatives.
  Places -> catalog id (city or country) via the lookups, currencies -> ISO 4217, dates -> ISO
  date with the fixed reference date (a duration date_end -> date_start + duration). A value
  that does not normalize is compared as its raw span (lowercased, whitespace-normalized);
  a normalized value never equals a raw one.
- Structure = the multiset of predicted subcategories equals the gold one.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np

from travel_agent.core.schemas import ParsedQuery, Request
from travel_agent.normalization.dates import resolve_dates
from travel_agent.normalization.lookups import Lookups
from travel_agent.normalization.normalize import resolve_currency
from travel_agent.normalization.text_norm import fold, squash_spaces

PLACE_FIELDS = ("origin", "destination")
CURRENCY_FIELDS = ("currency_from", "currency_to", "budget_currency")
NUMBER_FIELDS = ("travelers", "budget_amount", "amount")


# ---- normalization of one request ---------------------------------------------------------


def _raw_key(raw: str) -> str:
    return "raw:" + squash_spaces(raw.lower().strip())


def entity_values(request: Request, lang: str, ref: date, lookups: Lookups) -> dict[str, Any]:
    """{field: comparable value} for the fields a request sets."""
    ent = request.entities
    out: dict[str, Any] = {}
    for name in PLACE_FIELDS:
        raw = getattr(ent, name)
        if raw:
            match = lookups.resolve_place(raw, ("city", "country", "other_country"))
            out[name] = f"{match.kind}:{match.id}" if match else "raw:" + fold(raw)
    for name in CURRENCY_FIELDS:
        raw = getattr(ent, name)
        if raw:
            code = resolve_currency(lookups, raw)
            out[name] = f"iso:{code}" if code else _raw_key(raw)
    if ent.date_start or ent.date_end:
        rng = resolve_dates(ent.date_start, ent.date_end, lang, ref)
        for name, raw, value in (
            ("date_start", ent.date_start, rng.start),
            ("date_end", ent.date_end, rng.end),
        ):
            if raw:
                out[name] = value.isoformat() if value else _raw_key(raw)
    for name in NUMBER_FIELDS:
        number = getattr(ent, name)
        if number is not None:
            out[name] = round(float(number), 6)
    return out


# ---- per-query scoring --------------------------------------------------------------------


@dataclass(frozen=True)
class FieldCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0


def compare_fields(pred: dict[str, Any], gold: dict[str, Any]) -> dict[str, FieldCounts]:
    """Per-field TP/FP/FN for one pair of requests (a wrong value is one FP and one FN)."""
    out: dict[str, FieldCounts] = {}
    for name in set(pred) | set(gold):
        if name in pred and name in gold:
            ok = pred[name] == gold[name]
            out[name] = FieldCounts(int(ok), int(not ok), int(not ok))
        elif name in pred:
            out[name] = FieldCounts(0, 1, 0)
        else:
            out[name] = FieldCounts(0, 0, 1)
    return out


def _add(total: dict[str, FieldCounts], part: dict[str, FieldCounts]) -> None:
    for name, c in part.items():
        t = total.get(name, FieldCounts())
        total[name] = FieldCounts(t.tp + c.tp, t.fp + c.fp, t.fn + c.fn)


def align_requests(
    pred: Sequence[dict[str, Any]], gold: Sequence[dict[str, Any]]
) -> dict[str, FieldCounts]:
    """Field counts over requests of one subcategory: the pairing with the most true positives
    (at most 3 requests per query, so all pairings are tried)."""
    best: dict[str, FieldCounts] = {}
    best_tp = -1
    pairings: list[list[tuple[dict[str, Any], dict[str, Any]]]] = []
    if len(pred) <= len(gold):
        for order in itertools.permutations(range(len(gold))):
            pairs = [(pred[i], gold[j]) for i, j in enumerate(order[: len(pred)])]
            pairings.append(pairs + [({}, gold[j]) for j in order[len(pred) :]])
    else:
        for order in itertools.permutations(range(len(pred))):
            pairs = [(pred[j], gold[i]) for i, j in enumerate(order[: len(gold)])]
            pairings.append(pairs + [(pred[j], {}) for j in order[len(gold) :]])
    for pairs in pairings:
        total: dict[str, FieldCounts] = {}
        for p, g in pairs:
            _add(total, compare_fields(p, g))
        tp = sum(c.tp for c in total.values())
        if tp > best_tp:
            best, best_tp = total, tp
    return best


@dataclass(frozen=True)
class QueryScore:
    gold_labels: frozenset[str]
    pred_labels: frozenset[str]
    valid: bool
    n_gold_requests: int
    n_pred_requests: int
    structure_ok: bool
    fields: dict[str, FieldCounts] = field(default_factory=dict)

    @property
    def entity_tp(self) -> int:
        return sum(c.tp for c in self.fields.values())

    @property
    def entity_fp(self) -> int:
        return sum(c.fp for c in self.fields.values())

    @property
    def entity_fn(self) -> int:
        return sum(c.fn for c in self.fields.values())

    @property
    def full_match(self) -> bool:
        """Right structure and every entity right."""
        return self.structure_ok and self.entity_fp == 0 and self.entity_fn == 0


def score_query(
    gold: ParsedQuery,
    pred: ParsedQuery | None,
    lang: str,
    ref: date,
    lookups: Lookups,
    *,
    with_entities: bool = True,
) -> QueryScore:
    gold_reqs = list(gold.requests)
    pred_reqs = list(pred.requests) if pred else []
    gold_multiset = Counter(r.subcategory.value for r in gold_reqs)
    pred_multiset = Counter(r.subcategory.value for r in pred_reqs)
    fields: dict[str, FieldCounts] = {}
    if with_entities:
        for sub in set(gold_multiset) | set(pred_multiset):
            g = [entity_values(r, lang, ref, lookups) for r in gold_reqs if r.subcategory == sub]
            p = [entity_values(r, lang, ref, lookups) for r in pred_reqs if r.subcategory == sub]
            _add(fields, align_requests(p, g))
    return QueryScore(
        gold_labels=frozenset(gold_multiset),
        pred_labels=frozenset(pred_multiset),
        valid=pred is not None,
        n_gold_requests=len(gold_reqs),
        n_pred_requests=len(pred_reqs),
        structure_ok=gold_multiset == pred_multiset,
        fields=fields,
    )


# ---- aggregates ---------------------------------------------------------------------------


class ScoreTable:
    """Per-query counts as arrays, so a metric over any index sample is a few sums."""

    def __init__(self, scores: Sequence[QueryScore], labels: Sequence[str]) -> None:
        self.labels = list(labels)
        col = {name: i for i, name in enumerate(self.labels)}
        n, k = len(scores), len(self.labels)
        self.tp = np.zeros((n, k))
        self.fp = np.zeros((n, k))
        self.fn = np.zeros((n, k))
        for i, s in enumerate(scores):
            for name in s.pred_labels & s.gold_labels:
                self.tp[i, col[name]] = 1
            for name in s.pred_labels - s.gold_labels:
                self.fp[i, col[name]] = 1
            for name in s.gold_labels - s.pred_labels:
                self.fn[i, col[name]] = 1
        self.exact = np.array([s.pred_labels == s.gold_labels for s in scores], dtype=float)
        self.valid = np.array([s.valid for s in scores], dtype=float)
        self.ent = np.array([[s.entity_tp, s.entity_fp, s.entity_fn] for s in scores], dtype=float)
        self.count_ok = np.array(
            [s.n_pred_requests == s.n_gold_requests for s in scores], dtype=float
        )
        self.multi = np.array([s.n_gold_requests > 1 for s in scores], dtype=bool)
        self.structure = np.array([s.structure_ok for s in scores], dtype=float)
        self.full = np.array([s.full_match for s in scores], dtype=float)


def _f1(tp: float, fp: float, fn: float) -> float:
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else float("nan")


def micro_f1(t: ScoreTable, idx: np.ndarray) -> float:
    return _f1(t.tp[idx].sum(), t.fp[idx].sum(), t.fn[idx].sum())


def macro_f1(t: ScoreTable, idx: np.ndarray) -> float:
    """Mean F1 over the subcategories that occur (gold or predicted) in the sample."""
    tp, fp, fn = t.tp[idx].sum(0), t.fp[idx].sum(0), t.fn[idx].sum(0)
    present = (tp + fp + fn) > 0
    if not present.any():
        return float("nan")
    return float(np.mean(2 * tp[present] / (2 * tp[present] + fp[present] + fn[present])))


def exact_set(t: ScoreTable, idx: np.ndarray) -> float:
    return float(t.exact[idx].mean())


def valid_rate(t: ScoreTable, idx: np.ndarray) -> float:
    return float(t.valid[idx].mean())


def invalid_rate(t: ScoreTable, idx: np.ndarray) -> float:
    return 1.0 - valid_rate(t, idx)


def entity_precision(t: ScoreTable, idx: np.ndarray) -> float:
    tp, fp, _ = t.ent[idx].sum(0)
    return tp / (tp + fp) if tp + fp else float("nan")


def entity_recall(t: ScoreTable, idx: np.ndarray) -> float:
    tp, _, fn = t.ent[idx].sum(0)
    return tp / (tp + fn) if tp + fn else float("nan")


def entity_f1(t: ScoreTable, idx: np.ndarray) -> float:
    tp, fp, fn = t.ent[idx].sum(0)
    return _f1(tp, fp, fn)


def count_accuracy(t: ScoreTable, idx: np.ndarray) -> float:
    return float(t.count_ok[idx].mean())


def multi_structure(t: ScoreTable, idx: np.ndarray) -> float:
    """Exact structure match on the queries whose gold has several requests."""
    sel = idx[t.multi[idx]]
    return float(t.structure[sel].mean()) if len(sel) else float("nan")


def full_parse(t: ScoreTable, idx: np.ndarray) -> float:
    return float(t.full[idx].mean())


Metric = Callable[[ScoreTable, np.ndarray], float]

METRICS: dict[str, Metric] = {
    "micro_f1": micro_f1,
    "macro_f1": macro_f1,
    "exact_set": exact_set,
    "entity_p": entity_precision,
    "entity_r": entity_recall,
    "entity_f1": entity_f1,
    "count_acc": count_accuracy,
    "multi_structure": multi_structure,
    "full_parse": full_parse,
    "invalid_rate": invalid_rate,
}
SUBCATEGORY_METRICS = ("micro_f1", "macro_f1", "exact_set")
LOWER_IS_BETTER = frozenset({"invalid_rate"})


# ---- paired bootstrap ---------------------------------------------------------------------


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


def _ci(samples: np.ndarray) -> tuple[float, float]:
    finite = samples[np.isfinite(samples)]
    if not len(finite):
        return (float("nan"), float("nan"))
    return (float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)))


def bootstrap_indices(idx: np.ndarray, resamples: int, seed: int) -> np.ndarray:
    """(resamples, len(idx)) array of query indices drawn with replacement, shared by every
    contender so comparisons are paired."""
    rng = np.random.default_rng(seed)
    return idx[rng.integers(0, len(idx), size=(resamples, len(idx)))]


def estimate(metric: Metric, table: ScoreTable, idx: np.ndarray, draws: np.ndarray) -> Estimate:
    samples = np.array([metric(table, d) for d in draws])
    low, high = _ci(samples)
    return Estimate(metric(table, idx), low, high)


def paired_difference(
    metric: Metric, a: ScoreTable, b: ScoreTable, idx: np.ndarray, draws: np.ndarray
) -> Estimate:
    """metric(a) - metric(b) with the CI of the difference on the same resampled queries."""
    samples = np.array([metric(a, d) - metric(b, d) for d in draws])
    low, high = _ci(samples)
    return Estimate(metric(a, idx) - metric(b, idx), low, high)
