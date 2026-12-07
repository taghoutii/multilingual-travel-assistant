from datetime import date

import numpy as np
import pytest

from travel_agent.core.schemas import ParsedQuery
from travel_agent.eval.benchmark_metrics import (
    ScoreTable,
    align_requests,
    bootstrap_indices,
    compare_fields,
    entity_f1,
    entity_values,
    estimate,
    exact_set,
    full_parse,
    macro_f1,
    micro_f1,
    multi_structure,
    paired_difference,
    score_query,
)
from travel_agent.normalization.lookups import Lookups, get_lookups

REF = date(2026, 12, 1)
LABELS = ["flight_search", "hotel_search", "weather", "payment_info"]


@pytest.fixture(scope="module")
def lookups() -> Lookups:
    return get_lookups()


def pq(*requests: tuple[str, dict]) -> ParsedQuery:
    return ParsedQuery.model_validate(
        {"requests": [{"subcategory": s, "entities": e} for s, e in requests]}
    )


def test_entity_values_normalize_places_currencies_dates(lookups: Lookups) -> None:
    a = pq(
        (
            "hotel_search",
            {
                "destination": "Lisbone",
                "date_start": "12 avril",
                "date_end": "3 nuits",
                "budget_currency": "euros",
            },
        )
    )
    b = pq(
        (
            "hotel_search",
            {
                "destination": "Lisbonne",
                "date_start": "12/04",
                "date_end": "15 avril",
                "budget_currency": "EUR",
            },
        )
    )
    va = entity_values(a.requests[0], "fr", REF, lookups)
    vb = entity_values(b.requests[0], "fr", REF, lookups)
    assert va == vb
    assert va["date_start"] == "2027-04-12"


def test_unnormalizable_dates_compare_raw_and_never_match_iso(lookups: Lookups) -> None:
    raw = pq(("weather", {"destination": "Paris", "date_start": "Quand Il Fera Beau"}))
    raw2 = pq(("weather", {"destination": "Paris", "date_start": "quand  il fera beau"}))
    iso = pq(("weather", {"destination": "Paris", "date_start": "demain"}))
    v1, v2, v3 = (entity_values(q.requests[0], "fr", REF, lookups) for q in (raw, raw2, iso))
    assert v1["date_start"] == v2["date_start"]
    assert v1["date_start"] != v3["date_start"]


def test_compare_fields_counts_wrong_value_as_fp_and_fn() -> None:
    counts = compare_fields({"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 9, "d": 4})
    assert (counts["a"].tp, counts["a"].fp, counts["a"].fn) == (1, 0, 0)
    assert (counts["b"].tp, counts["b"].fp, counts["b"].fn) == (0, 1, 1)
    assert (counts["c"].fp, counts["d"].fn) == (1, 1)


def test_align_requests_picks_best_pairing_and_counts_unpaired() -> None:
    gold = [{"destination": "city:paris"}, {"destination": "city:rome"}]
    pred = [{"destination": "city:rome"}]
    counts = align_requests(pred, gold)
    assert counts["destination"].tp == 1 and counts["destination"].fn == 1
    counts = align_requests(gold, pred)  # extra predicted request -> FP
    assert counts["destination"].tp == 1 and counts["destination"].fp == 1
    assert align_requests([], []) == {}


def test_score_query_invalid_prediction_predicts_nothing(lookups: Lookups) -> None:
    gold = pq(("weather", {"destination": "Paris"}))
    s = score_query(gold, None, "en", REF, lookups)
    assert not s.valid and s.pred_labels == frozenset() and s.entity_fn == 1
    assert not s.full_match


def test_duplicate_request_keeps_label_set_but_breaks_structure(lookups: Lookups) -> None:
    gold = pq(("payment_info", {}))
    pred = pq(("payment_info", {}), ("payment_info", {}))
    s = score_query(gold, pred, "en", REF, lookups)
    assert s.pred_labels == s.gold_labels
    assert not s.structure_ok and not s.full_match


def test_aggregates_and_bootstrap(lookups: Lookups) -> None:
    golds = [
        pq(("weather", {"destination": "Paris"})),
        pq(("flight_search", {"destination": "Rome"}), ("hotel_search", {"destination": "Rome"})),
        pq(("payment_info", {})),
    ]
    good = [score_query(g, g, "en", REF, lookups) for g in golds]
    preds = [golds[0], pq(("flight_search", {"destination": "Rome"})), pq(("weather", {}))]
    bad = [score_query(g, p, "en", REF, lookups) for g, p in zip(golds, preds, strict=True)]
    tg, tb = ScoreTable(good, LABELS), ScoreTable(bad, LABELS)
    idx = np.arange(3)
    assert micro_f1(tg, idx) == 1.0 and exact_set(tg, idx) == 1.0 and full_parse(tg, idx) == 1.0
    # bad: tp = weather, flight; fp = weather (q3); fn = hotel, payment
    assert micro_f1(tb, idx) == pytest.approx(2 * 2 / (2 * 2 + 1 + 2))
    assert macro_f1(tb, idx) == pytest.approx(np.mean([1.0, 0.0, 2 / 3, 0.0]))
    assert exact_set(tb, idx) == pytest.approx(1 / 3)
    assert multi_structure(tb, idx) == 0.0
    assert entity_f1(tb, idx) == pytest.approx(2 * 2 / (2 * 2 + 0 + 1))
    draws = bootstrap_indices(idx, 200, seed=42)
    assert draws.shape == (200, 3)
    assert np.array_equal(draws, bootstrap_indices(idx, 200, seed=42))
    est = estimate(micro_f1, tg, idx, draws)
    assert (est.value, est.low, est.high) == (1.0, 1.0, 1.0)
    diff = paired_difference(micro_f1, tb, tg, idx, draws)
    assert diff.value < 0 and diff.low <= diff.value <= diff.high
