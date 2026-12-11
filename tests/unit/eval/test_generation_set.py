"""Generation eval set: stratified selection, injected failures, results rebuilt from the trace."""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any

import pytest

from tests.fakes import make_pipeline, parsed, req
from travel_agent.core.taxonomy import get_taxonomy
from travel_agent.eval.generation_set import (
    EvalItem,
    ForcedFailure,
    generation_info,
    pick_injections,
    results_from_trace,
    select_queries,
)

SUBCATS = ["weather", "currency_exchange", "flight_baggage", "food", "hotel_search"]


def _records() -> list[dict[str, Any]]:
    rows = []
    for lang in ("fr", "en", "ar"):
        for i in range(30):
            sub = SUBCATS[i % len(SUBCATS)]
            requests = [{"subcategory": sub, "entities": {}}]
            if i % 10 == 9:
                requests.append({"subcategory": "food", "entities": {}})
            rows.append(
                {
                    "id": f"{lang}-{i:02d}",
                    "text": f"{lang} query {i}",
                    "lang": lang,
                    "in_scope": True,
                    "label": {"requests": requests},
                    "meta": {"out_of_catalog": True} if i == 0 else None,
                }
            )
    rows.append({"id": "off", "text": "x", "lang": "en", "in_scope": False, "label": None})
    return rows


def test_selection_is_stratified_seeded_and_keeps_out_of_catalog() -> None:
    records = _records()
    items = select_queries(records, 30, seed=1)
    assert len(items) == 30
    assert Counter(i.lang for i in items) == {"fr": 10, "en": 10, "ar": 10}
    assert sum(i.out_of_catalog for i in items) == 3
    assert "off" not in {i.id for i in items}
    for lang in ("fr", "en", "ar"):  # every bucket is drawn before any bucket twice
        buckets = Counter(
            "multi" if r["id"].endswith("9") else r["label"]["requests"][0]["subcategory"]
            for r in records
            if r["id"] in {i.id for i in items if i.lang == lang}
        )
        assert len(buckets) == len(SUBCATS) + 1
    assert select_queries(records, 30, seed=1) == items
    with pytest.raises(ValueError, match="in scope"):
        select_queries(records, 500, seed=1)


def test_injections_target_data_handlers_and_balance_kinds() -> None:
    records = _records()
    items = select_queries(records, 60, seed=1)
    labels = {r["id"]: r["label"] for r in records if r["in_scope"]}
    injected = pick_injections(items, labels, get_taxonomy(), 4, 3, seed=1)
    assert Counter(i.inject_kind for i in injected) == {"unavailable": 4, "error": 3}
    assert {i.inject_handler for i in injected} <= {"weather", "currency", "hotels", "flights"}
    assert all(i.id == f"{i.test_id}#{i.inject_kind}" and not i.out_of_catalog for i in injected)
    assert len({i.test_id for i in injected}) == len(injected)
    assert len({i.lang for i in injected}) == 3
    with pytest.raises(ValueError, match="candidate"):
        pick_injections(items, labels, get_taxonomy(), 50, 50, seed=1)


def test_eval_item_round_trip() -> None:
    item = EvalItem("a#error", "a", "t", "fr", "weather", "error")
    assert EvalItem.from_dict(item.as_dict()) == item


@pytest.mark.parametrize("kind", ["unavailable", "error"])
def test_forced_failure_through_the_pipeline(kind: str) -> None:
    h = make_pipeline({"weather in Rome": [parsed(req("weather", destination="Rome"))]})
    h.pipeline.deps.handlers["weather"] = ForcedFailure("weather", kind)  # type: ignore[arg-type]
    response = asyncio.run(h.turn("weather in Rome"))
    trace = [t.model_dump(mode="json") for t in response.trace]
    results = results_from_trace(trace)
    assert [r["status"] for r in results] == [kind]
    assert results[0]["source"] == ("handler:weather" if kind == "error" else "injected:weather")
    assert generation_info(trace)["used_llm"] is True
    assert h.llm.payload()["results"][0]["status"] == kind  # model B saw the failure


def test_results_from_trace_without_handlers() -> None:
    assert results_from_trace([{"stage": "scope_gate", "details": {}}]) == []
    assert generation_info([]) == {}
