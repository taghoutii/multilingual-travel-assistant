"""Stage 5: per-session dialogue state (in memory, keyed by session_id).

Rules:
- Carry-over: a *required* slot that a request is missing is filled from the previous turn's
  value of the same slot (e.g. "and the weather there?" reuses the destination). A country is
  carried only into `visa_documents`; a place outside the catalog is carried as unsupported.
- A duration end date ("3 nights") is recomputed when the start date is carried over; an end
  date before the start date makes both dates missing, so the user is asked for both.
- Defaults from taxonomy.yaml (`travelers: 1`, `amount: 1`) fill absent optional slots.
- A request with a place outside the catalog is ready (its handler answers "unsupported");
  otherwise a request missing a required slot (absent, or a date/currency that did not
  normalize) is incomplete.
- Clarification: when a clarification is open, model A reads the pending text + the reply as one
  message (stage 2 builds it). A new clarification is kept for at most `MAX_PENDING_TURNS` turns.
"""

from __future__ import annotations

from typing import Any

from travel_agent.core.taxonomy import Taxonomy
from travel_agent.normalization.normalize import NormalizedRequest, Place
from travel_agent.pipeline.context import Pending, SessionState

MAX_PENDING_TURNS = 2


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def load(self, session_id: str) -> SessionState:
        return self._sessions.get(session_id, SessionState()).model_copy(deep=True)

    def save(self, session_id: str, state: SessionState) -> None:
        self._sessions[session_id] = state

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


def carry_over(req: NormalizedRequest, state: SessionState, taxonomy: Taxonomy) -> None:
    sub = str(req.subcategory)
    for slot in taxonomy.subcategories[sub].required_slots:
        if req.has(slot) or slot in req.unparsed:
            continue
        if slot in state.slots:
            value = state.slots[slot]
            if isinstance(value, Place) and value.kind == "country" and sub != "visa_documents":
                continue
            setattr(req, slot, value)
            req.carried_over.append(slot)
        elif slot in state.unsupported_slots:
            req.unsupported[slot] = state.unsupported_slots[slot]
            req.carried_over.append(slot)
        if slot == "date_start" and slot in req.carried_over:
            req.sync_end()  # the start date changed: recompute a duration, check the order


def apply_defaults(req: NormalizedRequest, taxonomy: Taxonomy) -> None:
    for slot, value in taxonomy.subcategories[str(req.subcategory)].defaults.items():
        if req.value(slot) is None:
            setattr(req, slot, value)
            req.defaults_applied.append(slot)


def missing_slots(req: NormalizedRequest, taxonomy: Taxonomy) -> list[str]:
    if req.unsupported:
        return []
    spec = taxonomy.subcategories[str(req.subcategory)]
    missing = [slot for slot in spec.required_slots if not req.has(slot)]
    if req.dates_conflict:  # end before start: ask for both dates the request uses
        missing += [s for s in ("date_start", "date_end") if s in spec.slots and s not in missing]
    return missing


def remembered_slots(requests: list[NormalizedRequest]) -> tuple[dict[str, Any], dict[str, str]]:
    """Slot values of this turn (the last request wins), for the next turn's carry-over."""
    slots: dict[str, Any] = {}
    unsupported: dict[str, str] = {}
    for req in requests:
        for name in NormalizedRequest.model_fields:
            if name in {
                "subcategory",
                "raw",
                "unsupported",
                "unparsed",
                "carried_over",
                "end_duration_days",
                "dates_conflict",
            }:
                continue
            if name in {"defaults_applied"} or name in req.defaults_applied:
                continue
            value = req.value(name)
            if value is not None:
                slots[name] = value
                unsupported.pop(name, None)
        for name, raw in req.unsupported.items():
            unsupported[name] = raw
            slots.pop(name, None)
    return slots, unsupported


def next_pending(previous: Pending | None, text: str) -> Pending | None:
    turns = previous.turns + 1 if previous else 1
    return Pending(text=text, turns=turns) if turns <= MAX_PENDING_TURNS else None


def update_state(
    state: SessionState,
    requests: list[NormalizedRequest],
    pending: Pending | None,
) -> None:
    slots, unsupported = remembered_slots(requests)
    state.slots.update(slots)
    for name in slots:
        state.unsupported_slots.pop(name, None)
    for name, raw in unsupported.items():
        state.unsupported_slots[name] = raw
        state.slots.pop(name, None)
    state.pending = pending
