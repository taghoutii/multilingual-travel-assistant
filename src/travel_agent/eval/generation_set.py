"""Generation eval set: which test queries the pipeline answers, and which get an injected failure.

- `select_queries`: `n` in-scope test queries, seeded. Each language gets a share proportional to
  its size in the test set; within a language, queries are drawn round-robin over buckets (the
  subcategory of single-request queries, "multi" for the others), so every subcategory is
  represented. Queries with a city outside the catalog are always kept (they check the
  "not supported" answer).
- `pick_injections`: among the selected queries whose first request goes to a data handler
  (weather, currency, flights, hotels), `n_unavailable` + `n_error` copies are made with that
  handler forced to fail, spread over the languages.
- `ForcedFailure`: the handler that replaces the real one for an injected item: it returns
  "unavailable", or raises so that `run_handler` turns it into the usual "error" result.
- `results_from_trace`: the handler results of a turn, rebuilt from its trace (the handlers
  stage records status, source, missing slots and data in the same order).
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from travel_agent.core.schemas import HandlerResult
from travel_agent.core.taxonomy import Taxonomy
from travel_agent.handlers.base import HandlerContext, HandlerError, result
from travel_agent.normalization.normalize import NormalizedRequest

LANGS = ("fr", "en", "ar")
INJECTABLE_HANDLERS = ("weather", "currency", "flights", "hotels")
FailureKind = Literal["unavailable", "error"]


@dataclass(frozen=True)
class EvalItem:
    id: str  # test id, or "<test id>#unavailable" / "<test id>#error" for an injected failure
    test_id: str
    text: str
    lang: str
    inject_handler: str | None = None
    inject_kind: FailureKind | None = None
    out_of_catalog: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "test_id": self.test_id,
            "text": self.text,
            "lang": self.lang,
            "inject_handler": self.inject_handler,
            "inject_kind": self.inject_kind,
            "out_of_catalog": self.out_of_catalog,
        }

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> EvalItem:
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__})  # type: ignore[arg-type]


def _bucket(record: dict[str, Any]) -> str:
    requests = record["label"]["requests"]
    return "multi" if len(requests) > 1 else str(requests[0]["subcategory"])


def _is_ooc(record: dict[str, Any]) -> bool:
    return bool((record.get("meta") or {}).get("out_of_catalog"))


def _quotas(counts: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder split of n proportional to counts."""
    total = sum(counts.values())
    exact = {k: n * c / total for k, c in counts.items()}
    quota = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - quota[k], reverse=True)[
        : n - sum(quota.values())
    ]:
        quota[k] += 1
    return quota


def select_queries(records: list[dict[str, Any]], n: int, seed: int) -> list[EvalItem]:
    in_scope = [r for r in records if r.get("in_scope")]
    if n > len(in_scope):
        raise ValueError(f"asked for {n} queries, the test set has {len(in_scope)} in scope")
    rng = random.Random(seed)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in in_scope:
        by_lang[r["lang"]].append(r)
    quotas = _quotas({lang: len(rows) for lang, rows in by_lang.items()}, n)
    chosen: list[dict[str, Any]] = []
    for lang in sorted(by_lang):
        rows = by_lang[lang]
        picked = [r for r in rows if _is_ooc(r)][: quotas[lang]]
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sorted(rows, key=lambda r: str(r["id"])):
            if not _is_ooc(r):
                buckets[_bucket(r)].append(r)
        for rows_in_bucket in buckets.values():
            rng.shuffle(rows_in_bucket)
        order = sorted(buckets)
        rng.shuffle(order)
        while len(picked) < quotas[lang] and any(buckets.values()):
            for name in order:
                if buckets[name] and len(picked) < quotas[lang]:
                    picked.append(buckets[name].pop())
        chosen.extend(picked)
    return [
        EvalItem(
            str(r["id"]), str(r["id"]), str(r["text"]), str(r["lang"]), out_of_catalog=_is_ooc(r)
        )
        for r in sorted(chosen, key=lambda r: str(r["id"]))
    ]


def pick_injections(
    items: list[EvalItem],
    labels: dict[str, dict[str, Any]],
    taxonomy: Taxonomy,
    n_unavailable: int,
    n_error: int,
    seed: int,
) -> list[EvalItem]:
    """Copies of selected queries with the handler of their first request forced to fail."""
    rng = random.Random(seed)
    candidates: dict[str, list[tuple[EvalItem, str]]] = defaultdict(list)
    for item in items:
        if item.out_of_catalog:
            continue
        first = labels[item.test_id]["requests"][0]["subcategory"]
        handler = taxonomy.subcategories[first].handler
        if handler in INJECTABLE_HANDLERS:
            candidates[item.lang].append((item, handler))
    for rows in candidates.values():
        rng.shuffle(rows)
    pool: list[tuple[EvalItem, str]] = []
    while any(candidates.values()):  # alternate languages
        for lang in LANGS:
            if candidates[lang]:
                pool.append(candidates[lang].pop())
    needed = n_unavailable + n_error
    if needed > len(pool):
        raise ValueError(f"{needed} injected failures asked, {len(pool)} candidate queries")
    # alternate the two kinds while both are left, then the rest of the larger one
    kinds: list[FailureKind] = []
    left = {"unavailable": n_unavailable, "error": n_error}
    while len(kinds) < needed:
        for kind in ("unavailable", "error"):
            if left[kind] > 0:
                left[kind] -= 1
                kinds.append(kind)
    return [
        EvalItem(f"{item.test_id}#{kind}", item.test_id, item.text, item.lang, handler, kind)
        for (item, handler), kind in zip(pool[:needed], kinds, strict=True)
    ]


class ForcedFailure:
    """Stands in for a data handler: always fails the way `kind` says."""

    def __init__(self, name: str, kind: FailureKind) -> None:
        self.name = name
        self.kind = kind

    async def handle(self, req: NormalizedRequest, ctx: HandlerContext) -> HandlerResult:
        if self.kind == "error":
            raise HandlerError("injected failure")
        return result(req, "unavailable", {"reason": "no_data"}, f"injected:{self.name}")


def results_from_trace(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Handler results of a turn (subcategory, status, source, missing_slots, data)."""
    stage = next((s for s in trace if s.get("stage") == "handlers"), None)
    if stage is None:
        return []
    details = stage.get("details", {})
    return [
        {
            "subcategory": row["subcategory"],
            "status": row["status"],
            "source": row["source"],
            "missing_slots": row.get("missing_slots", []),
            "data": data,
        }
        for row, data in zip(details.get("results", []), details.get("data", []), strict=True)
    ]


def generation_info(trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Details of the generation stage ({} when the turn stopped before it)."""
    stage = next((s for s in trace if s.get("stage") == "generation"), None)
    return dict(stage.get("details", {})) if stage else {}
