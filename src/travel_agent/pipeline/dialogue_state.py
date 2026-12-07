"""Stage 5: per-session dialogue state (in memory, keyed by session_id).

Rules:
- Carry-over: a *required* slot that a request is missing is filled from the previous turn's
  value of the same slot (e.g. "and the weather there?" reuses the destination). A country is
  carried only into `visa_documents`; a place outside the catalog is carried as unsupported.
- A slot waiting for a city choice (a country with several catalog cities) is never filled from
  the session: the user is asked which city.
- A duration end date ("3 nights") is recomputed when the start date is carried over; an end
  date before the start date makes both dates missing, so the user is asked for both.
- Defaults from taxonomy.yaml (`travelers: 1`, `amount: 1`) fill absent optional slots.
- A request with a place outside the catalog is ready (its handler answers "unsupported");
  otherwise a request missing a required slot (absent, or a date/currency that did not
  normalize) is incomplete.
- Clarification: when a clarification is open, model A reads the pending text + the reply as one
  message (stage 2 builds it). A new clarification is kept for at most `MAX_PENDING_TURNS` turns.
- Expiry: `SessionStore.prune` drops idle sessions and caps their number (called by the serving
  layer before each turn; settings: serving).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Set
from typing import Any

from travel_agent.core.taxonomy import Taxonomy
from travel_agent.normalization.normalize import NormalizedRequest, Place
from travel_agent.pipeline.context import Pending, SessionState

MAX_PENDING_TURNS = 2


class SessionStore:
    """Sessions in memory, with the time each was last saved (for `prune`)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._last_seen: dict[str, float] = {}
        self._clock = clock

    def __len__(self) -> int:
        return len(self._sessions)

    def __contains__(self, session_id: object) -> bool:
        return session_id in self._sessions

    def load(self, session_id: str) -> SessionState:
        return self._sessions.get(session_id, SessionState()).model_copy(deep=True)

    def save(self, session_id: str, state: SessionState) -> None:
        self._sessions[session_id] = state
        self._last_seen[session_id] = self._clock()

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._last_seen.pop(session_id, None)

    def prune(
        self,
        idle_s: float,
        max_sessions: int,
        incoming: str | None = None,
        keep: Set[str] = frozenset(),
    ) -> list[str]:
        """Drop sessions idle for more than `idle_s`, then the least recently used ones until
        the incoming session fits within `max_sessions`. Sessions in `keep` (turn running) stay.
        Returns the dropped ids."""
        now = self._clock()
        dropped = [
            sid for sid, seen in self._last_seen.items() if now - seen > idle_s and sid not in keep
        ]
        for sid in dropped:
            self.reset(sid)
        room = max_sessions - (1 if incoming is not None and incoming not in self else 0)
        for sid in sorted(self._last_seen, key=self._last_seen.__getitem__):
            if len(self) <= room:
                break
            if sid not in keep and sid != incoming:
                self.reset(sid)
                dropped.append(sid)
        return dropped


def carry_over(req: NormalizedRequest, state: SessionState, taxonomy: Taxonomy) -> None:
    sub = str(req.subcategory)
    for slot in taxonomy.subcategories[sub].required_slots:
        if req.has(slot) or slot in req.unparsed or slot in req.city_choice:
            continue  # a country named this turn wins over the remembered city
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
                "city_choice",
                "from_country",
                "destination_source",
                "date_start_from_end",
                "shared_slots",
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
