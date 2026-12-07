"""Objects shared by the pipeline stages: TurnContext, Stop, TurnResponse, StageTrace.

Each stage receives the TurnContext and returns it updated, or `Stop(response)` for an early exit
(off-topic refusal, clarification, template reply). The trace holds one StageTrace per stage run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from travel_agent.core.schemas import HandlerResult, ParsedQuery
from travel_agent.gate.language_id import LanguageResult
from travel_agent.gate.scope_gate import ScopeDecision
from travel_agent.normalization.normalize import NormalizedRequest
from travel_agent.understanding.base import Prediction

StageStatus = Literal["ok", "stop", "error"]


class StageTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str
    status: StageStatus
    latency_ms: float
    details: dict[str, Any] = Field(default_factory=dict)  # JSON-ready stage outputs


class TurnResponse(BaseModel):
    """What one turn returns (the API's /chat body is built from it)."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    language: Literal["fr", "en", "ar"] | None = None  # the reply language
    trace: list[StageTrace] = Field(default_factory=list)


@dataclass(frozen=True)
class Stop:
    """Early exit: the pipeline returns `response` (its trace is filled in by the pipeline)."""

    response: TurnResponse


class Pending(BaseModel):
    """A clarification still open: the text that needed it, and how many turns it has lasted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    turns: int = 1


class SessionState(BaseModel):
    """Per-session memory kept between turns (in memory, keyed by session_id)."""

    model_config = ConfigDict(extra="forbid")

    lang: Literal["fr", "en", "ar"] | None = None
    slots: dict[str, Any] = Field(default_factory=dict)  # last normalized value per slot
    unsupported_slots: dict[str, str] = Field(default_factory=dict)  # slot -> raw place
    pending: Pending | None = None
    turns: int = 0


@dataclass
class TurnContext:
    request_id: str
    session_id: str
    message: str  # as typed
    today: date  # reference date for normalization (runtime: today)
    session: SessionState  # loaded at turn start; saved back at turn end
    # [1] language
    language: LanguageResult | None = None
    notice: str | None = None  # unsupported-language line placed before the answer
    # [2] scope
    scope: ScopeDecision | None = None
    previous_pending: Pending | None = None  # clarification consumed by this turn
    understanding_input: str = ""  # message, or pending clarification text + reply
    # [3] understanding
    parsed: ParsedQuery | None = None
    understanding_path: str | None = None  # primary | retry | fallback
    understanding_attempts: list[Prediction] = field(default_factory=list)
    # [4] normalization
    normalized: list[NormalizedRequest] = field(default_factory=list)
    # [5] dialogue state
    ready: list[NormalizedRequest] = field(default_factory=list)
    missing: list[NormalizedRequest] = field(default_factory=list)
    missing_slots: dict[int, list[str]] = field(default_factory=dict)  # index in normalized
    # [6] router
    routes: list[tuple[int, str]] = field(default_factory=list)  # (index in normalized, handler)
    # [7] handlers
    handler_results: list[HandlerResult] = field(default_factory=list)
    # [8] generation
    answer: str | None = None
    # trace
    trace: list[StageTrace] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)  # current stage's trace details

    @property
    def lang(self) -> Literal["fr", "en", "ar"]:
        return self.language.lang if self.language else "en"

    def record(self, **fields: Any) -> None:
        """Add JSON-ready details to the current stage's trace entry."""
        self.details.update(fields)
