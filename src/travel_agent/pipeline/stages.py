"""The pipeline stages, in order (pipeline.STAGES). Each takes (TurnContext, PipelineDeps) and
returns the updated context or `Stop(response)` for an early exit; `ctx.record(...)` adds the
stage's details to the trace."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

import httpx2
import openai
from pydantic_core import to_jsonable_python

from travel_agent.core.config import Secrets, get_secrets, get_settings
from travel_agent.core.llm_client import LLMConfigError, LLMEmptyResponseError
from travel_agent.core.logging_setup import get_logger
from travel_agent.core.rate_limit import DailyLimitReached
from travel_agent.core.schemas import HandlerResult
from travel_agent.core.taxonomy import Taxonomy, get_taxonomy
from travel_agent.gate.language_id import Lang, LanguageResult
from travel_agent.gate.refusals import RefusalTemplates, get_refusals
from travel_agent.gate.scope_gate import ScopeDecision
from travel_agent.handlers.base import ChatModel, Handler, HandlerContext, run_handler
from travel_agent.normalization.lookups import Lookups, get_lookups
from travel_agent.normalization.normalize import NormalizedRequest, normalize_query
from travel_agent.pipeline import dialogue_state as ds
from travel_agent.pipeline.context import Stop, TurnContext, TurnResponse
from travel_agent.pipeline.generation import generate
from travel_agent.pipeline.router import route
from travel_agent.pipeline.templates import ClarifyTemplates, get_templates
from travel_agent.understanding.base import Understander
from travel_agent.understanding.factory import memory_mb
from travel_agent.understanding.prompt import InvalidOutputError
from travel_agent.understanding.robust import RobustUnderstander

logger = get_logger("pipeline")

LLM_ERRORS = (openai.APIError, DailyLimitReached, LLMEmptyResponseError, LLMConfigError)


class LanguageIdentifierLike(Protocol):
    def identify(self, text: str, previous: Lang | None = None) -> LanguageResult: ...


class ScopeGateLike(Protocol):
    def decide(self, text: str) -> ScopeDecision: ...


@dataclass
class PipelineDeps:
    language_id: LanguageIdentifierLike
    scope_gate: ScopeGateLike
    understander: Understander
    handlers: dict[str, Handler]
    http: httpx2.AsyncClient
    llm: ChatModel | None  # model B (generation and general-knowledge facts)
    lookups: Lookups = field(default_factory=get_lookups)
    taxonomy: Taxonomy = field(default_factory=get_taxonomy)
    templates: ClarifyTemplates = field(default_factory=get_templates)
    refusals: RefusalTemplates = field(default_factory=get_refusals)
    secrets: Secrets = field(default_factory=get_secrets)
    store: ds.SessionStore = field(default_factory=ds.SessionStore)
    today: Callable[[], date] = date.today
    understanding_info: dict[str, Any] = field(default_factory=dict)  # backend load stats
    stage_timeout_s: float | None = None  # None = no timeout per stage


def stop(answer: str) -> Stop:
    return Stop(TurnResponse(answer=answer))


def jsonable(value: Any) -> Any:
    return to_jsonable_python(value, exclude_none=True)


# ---- [1] language ---------------------------------------------------------------------------


async def language_id(ctx: TurnContext, deps: PipelineDeps) -> TurnContext | Stop:
    result = deps.language_id.identify(ctx.message, previous=ctx.session.lang)
    ctx.language = result
    if not result.supported:
        ctx.notice = deps.refusals.unsupported_language
    ctx.record(
        lang=result.lang,
        supported=result.supported,
        detected=result.detected,
        confidence=round(result.confidence, 3),
        reason=result.reason,
    )
    return ctx


# ---- [2] scope gate -------------------------------------------------------------------------


async def scope_gate(ctx: TurnContext, deps: PipelineDeps) -> TurnContext | Stop:
    # An open clarification is consumed by this turn: model A reads the pending text + reply.
    ctx.previous_pending = ctx.session.pending
    ctx.session.pending = None
    if ctx.previous_pending is not None:
        ctx.understanding_input = f"{ctx.previous_pending.text}\n{ctx.message}"
    else:
        ctx.understanding_input = ctx.message
    decision = deps.scope_gate.decide(ctx.understanding_input)
    ctx.scope = decision
    ctx.record(
        in_scope=decision.in_scope,
        score=round(decision.score, 4),
        threshold=round(decision.threshold, 4),
        with_pending_clarification=ctx.previous_pending is not None,
    )
    if not decision.in_scope:
        return stop(deps.refusals.off_topic_reply(ctx.lang))
    return ctx


# ---- [3] understanding (model A) ------------------------------------------------------------


def _attempts(ctx: TurnContext, understander: Understander) -> list[dict[str, Any]]:
    names: list[str] = []
    if isinstance(understander, RobustUnderstander):
        n_primary = 1 + understander.retries
        fallback = understander.fallback.name if understander.fallback else "fallback"
        names = [
            understander.primary.name if i < n_primary else fallback
            for i in range(len(ctx.understanding_attempts))
        ]
    rows = []
    for i, p in enumerate(ctx.understanding_attempts):
        rows.append(
            {
                "model": names[i] if names else understander.name,
                "valid": p.parsed is not None,
                "latency_ms": round(p.latency_ms, 1),
                "input_tokens": p.input_tokens,
                "output_tokens": p.output_tokens,
                "error": p.error,
            }
        )
    return rows


async def understanding(ctx: TurnContext, deps: PipelineDeps) -> TurnContext | Stop:
    understander = deps.understander
    ctx.record(backend=deps.understanding_info or None)
    try:
        if isinstance(understander, RobustUnderstander):
            res = await understander.parse_with_trace(ctx.understanding_input)
            ctx.parsed, ctx.understanding_path = res.parsed, res.path
            ctx.understanding_attempts = res.attempts
        else:
            prediction = await understander.predict(ctx.understanding_input)
            ctx.understanding_attempts = [prediction]
            if prediction.parsed is None:
                raise InvalidOutputError(prediction.error or "invalid output")
            ctx.parsed, ctx.understanding_path = prediction.parsed, "primary"
    except InvalidOutputError as error:
        ctx.record(path="failed", error=str(error), memory=memory_mb())
        return stop(deps.templates.not_understood[ctx.lang])
    except DailyLimitReached as error:
        ctx.record(path="failed", error=str(error))
        return stop(deps.templates.service_unavailable[ctx.lang])
    finally:
        attempts = _attempts(ctx, understander)
        ctx.record(
            attempts=attempts,
            model_latency_ms=round(sum(a["latency_ms"] for a in attempts), 1),
        )
    ctx.record(
        path=ctx.understanding_path,
        parsed=ctx.parsed.model_dump(mode="json", exclude_none=True),
        memory=memory_mb(),
    )
    return ctx


# ---- [4] normalization ----------------------------------------------------------------------


def _summary(req: NormalizedRequest) -> dict[str, Any]:
    data = req.model_dump(mode="json", exclude_none=True, exclude={"raw"})
    if not req.dates_conflict:
        data.pop("dates_conflict")
    if not req.date_start_from_end:
        data.pop("date_start_from_end")
    for name in ("origin", "destination"):
        place = getattr(req, name)
        if place is not None:
            data[name] = place.id
    data["city_choice"] = {
        field: {"country": c.country.id, "cities": [city.id for city in c.cities]}
        for field, c in req.city_choice.items()
    }
    return {k: v for k, v in data.items() if v not in ({}, [])}


def city_choices(req: NormalizedRequest) -> dict[str, Any]:
    """For model B: the cities to choose from, with their names in every language."""
    return {
        field: {"country": c.country.names, "cities": [city.names for city in c.cities]}
        for field, c in req.city_choice.items()
    }


async def normalization(ctx: TurnContext, deps: PipelineDeps) -> TurnContext | Stop:
    assert ctx.parsed is not None
    ctx.normalized = normalize_query(
        ctx.parsed.requests,
        ctx.lang,
        ctx.today,
        deps.lookups,
        text=ctx.understanding_input,
        taxonomy=deps.taxonomy,
    )
    ctx.record(requests=[_summary(r) for r in ctx.normalized])
    return ctx


# ---- [5] dialogue state ---------------------------------------------------------------------


async def dialogue_state(ctx: TurnContext, deps: PipelineDeps) -> TurnContext | Stop:
    for i, req in enumerate(ctx.normalized):
        ds.carry_over(req, ctx.session, deps.taxonomy)
        ds.apply_defaults(req, deps.taxonomy)
        missing = ds.missing_slots(req, deps.taxonomy)
        if missing:
            ctx.missing.append(req)
            ctx.missing_slots[i] = missing
        else:
            ctx.ready.append(req)
    pending = (
        ds.next_pending(ctx.previous_pending, ctx.understanding_input) if ctx.missing else None
    )
    ds.update_state(ctx.session, ctx.normalized, pending)
    ctx.record(
        carried_over={i: r.carried_over for i, r in enumerate(ctx.normalized) if r.carried_over},
        defaults_applied={
            i: r.defaults_applied for i, r in enumerate(ctx.normalized) if r.defaults_applied
        },
        missing_slots=ctx.missing_slots,
        pending_clarification=None if pending is None else pending.turns,
    )
    if ctx.missing and not ctx.ready:  # nothing to answer yet: ask, from a template
        return stop(clarification(ctx, deps.templates))
    return ctx


def clarification(ctx: TurnContext, templates: ClarifyTemplates) -> str:
    """One line per incomplete request; a slot waiting for a city choice gets its own
    "which city" line (duplicates, e.g. a flight and a hotel in the same country, merged)."""
    lang = ctx.lang
    lines: list[str] = []
    for i, slots in ctx.missing_slots.items():
        req = ctx.normalized[i]
        rest = [s for s in slots if s not in req.city_choice]
        for slot in slots:
            if slot in req.city_choice:
                choice = req.city_choice[slot]
                names = [city.names[lang] for city in choice.cities]
                lines.append(templates.which_city(lang, choice.country.names[lang], names))
        if rest:
            lines.append(templates.question(lang, [(str(req.subcategory), rest)]))
    return "\n".join(dict.fromkeys(lines))


# ---- [6] router -----------------------------------------------------------------------------


async def routing(ctx: TurnContext, deps: PipelineDeps) -> TurnContext | Stop:
    ctx.routes = [
        (i, route(str(req.subcategory), deps.taxonomy))
        for i, req in enumerate(ctx.normalized)
        if i not in ctx.missing_slots
    ]
    ctx.record(routes={str(ctx.normalized[i].subcategory): h for i, h in ctx.routes})
    return ctx


# ---- [7] handlers ---------------------------------------------------------------------------


def missing_result(req: NormalizedRequest, slots: list[str]) -> HandlerResult:
    known = _summary(req)
    for name in (
        "subcategory",
        "unparsed",
        "carried_over",
        "defaults_applied",
        "unsupported",
        "city_choice",
    ):
        known.pop(name, None)
    data: dict[str, Any] = {"known": known}
    if req.unparsed:
        data["could_not_understand"] = dict(req.unparsed)
    if req.city_choice:
        data["choose_city"] = city_choices(req)
    return HandlerResult(
        subcategory=req.subcategory,
        status="missing_slots",
        data=data,
        missing_slots=slots,
        source="dialogue_state",
    )


async def handlers(ctx: TurnContext, deps: PipelineDeps) -> TurnContext | Stop:
    cfg = get_settings().handlers
    hctx = HandlerContext(
        lang=ctx.lang,
        today=ctx.today,
        http=deps.http,
        secrets=deps.secrets,
        timeout_s=cfg.timeout_s,
        retries=cfg.retries,
        llm=deps.llm,
    )

    async def timed(i: int, name: str) -> tuple[int, HandlerResult, float]:
        start = time.perf_counter()
        res = await run_handler(deps.handlers[name], ctx.normalized[i], hctx)
        return i, res, (time.perf_counter() - start) * 1000

    done = await asyncio.gather(*(timed(i, name) for i, name in ctx.routes))
    by_index = {i: res for i, res, _ in done}
    latency = {i: round(ms, 1) for i, _, ms in done}
    for i, slots in ctx.missing_slots.items():
        by_index[i] = missing_result(ctx.normalized[i], slots)
    order = sorted(by_index)
    ctx.handler_results = [by_index[i] for i in order]
    rows = []
    for i in order:
        res = by_index[i]
        row: dict[str, Any] = {
            "subcategory": str(res.subcategory),
            "status": res.status,
            "source": res.source,
        }
        if i in latency:
            row["latency_ms"] = latency[i]
        if res.missing_slots:
            row["missing_slots"] = res.missing_slots
        rows.append(row)
    ctx.record(results=rows, data=[jsonable(r.data) for r in ctx.handler_results])
    return ctx


# ---- [8] generation (model B) ---------------------------------------------------------------


async def generation(ctx: TurnContext, deps: PipelineDeps) -> TurnContext | Stop:
    results = ctx.handler_results
    if results and all(r.source.startswith("template:") for r in results):
        ctx.answer = "\n\n".join(str(r.data["reply"]) for r in results)
        ctx.record(used_llm=False)
        return ctx
    if deps.llm is None:
        ctx.record(used_llm=False, error="no generation model configured")
        return stop(deps.templates.service_unavailable[ctx.lang])
    try:
        reply = await generate(deps.llm, ctx.message, ctx.lang, ctx.today, results, deps.refusals)
    except LLM_ERRORS as error:
        logger.error("generation_failed", extra={"stage": "generation", "error": str(error)})
        ctx.record(used_llm=True, error=f"{type(error).__name__}: {error}")
        return stop(deps.templates.service_unavailable[ctx.lang])
    ctx.record(
        used_llm=True,
        model=reply.model,
        latency_ms=round(reply.latency_ms, 1),
        input_tokens=reply.usage.prompt_tokens,
        output_tokens=reply.usage.completion_tokens,
        finish_reason=reply.finish_reason,
    )
    answer = reply.content.strip()
    if not answer:
        return stop(deps.templates.service_unavailable[ctx.lang])
    ctx.answer = answer
    return ctx
