"""Turn orchestration: runs the stages of one user message and returns the answer + trace.

The stage order is the `STAGES` list. Each stage gets the TurnContext and returns it updated, or
`Stop(response)` for an early exit; the trace records every stage run with its latency, status
and details. An unexpected exception in a stage, or a stage running longer than
`stage_timeout_s` (settings: serving), never crashes the turn: the user gets the
"service unavailable" template and the trace records the error. The session (language, slot
values, open clarification) is saved at the end of every turn.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import date
from typing import Any

import httpx2

from travel_agent.core.api_log import ApiCallLog
from travel_agent.core.config import get_settings
from travel_agent.core.logging_setup import get_logger, request_context
from travel_agent.pipeline.context import StageTrace, Stop, TurnContext, TurnResponse
from travel_agent.pipeline.stages import (
    PipelineDeps,
    dialogue_state,
    generation,
    handlers,
    jsonable,
    language_id,
    normalization,
    routing,
    scope_gate,
    understanding,
)
from travel_agent.understanding.factory import Backend

logger = get_logger("pipeline")

Stage = Callable[[TurnContext, PipelineDeps], Awaitable[TurnContext | Stop]]

STAGES: list[Stage] = [
    language_id,
    scope_gate,
    understanding,
    normalization,
    dialogue_state,
    routing,
    handlers,
    generation,
]


class Pipeline:
    def __init__(self, deps: PipelineDeps, stages: list[Stage] | None = None) -> None:
        self.deps = deps
        self.stages = stages or STAGES

    async def run_turn(self, session_id: str, message: str) -> TurnResponse:
        deps = self.deps
        with request_context() as request_id:
            ctx = TurnContext(
                request_id=request_id,
                session_id=session_id,
                message=message,
                today=deps.today(),
                session=deps.store.load(session_id),
            )
            response: TurnResponse | None = None
            for stage in self.stages:
                name = stage.__name__
                ctx.details = {}
                start = time.perf_counter()
                try:
                    out = await asyncio.wait_for(stage(ctx, deps), deps.stage_timeout_s)
                except Exception as error:
                    latency = _ms(start)
                    message = (
                        f"TimeoutError: stage exceeded {deps.stage_timeout_s} s"
                        if isinstance(error, TimeoutError)
                        else f"{type(error).__name__}: {error}"
                    )
                    detail = {**jsonable(ctx.details), "error": message}
                    ctx.trace.append(
                        StageTrace(stage=name, status="error", latency_ms=latency, details=detail)
                    )
                    logger.exception(
                        "stage_failed",
                        extra={"stage": name, "latency_ms": latency, "status": "error"},
                    )
                    response = TurnResponse(answer=deps.templates.service_unavailable[ctx.lang])
                    break
                latency = _ms(start)
                status = "stop" if isinstance(out, Stop) else "ok"
                ctx.trace.append(
                    StageTrace(
                        stage=name, status=status, latency_ms=latency, details=jsonable(ctx.details)
                    )
                )
                logger.info(
                    "stage_done", extra={"stage": name, "latency_ms": latency, "status": status}
                )
                if isinstance(out, Stop):
                    response = out.response
                    break
                ctx = out
            if response is None:
                response = TurnResponse(answer=ctx.answer or "")
            answer = response.answer
            if ctx.notice:
                answer = f"{ctx.notice}\n\n{answer}"
            self._save_session(ctx)
            return TurnResponse(answer=answer, language=ctx.lang, trace=ctx.trace)

    def _save_session(self, ctx: TurnContext) -> None:
        state = ctx.session
        if ctx.language is not None and ctx.language.supported:
            state.lang = ctx.language.lang
        state.turns += 1
        self.deps.store.save(ctx.session_id, state)

    def reset(self, session_id: str) -> None:
        self.deps.store.reset(session_id)

    async def aclose(self) -> None:
        await self.deps.http.aclose()
        closer = getattr(self.deps.llm, "aclose", None)
        if closer is not None:
            await closer()


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def new_session_id() -> str:
    return uuid.uuid4().hex


def build_pipeline(
    backend: Backend | None = None,
    today: Callable[[], date] | None = None,
    call_log: ApiCallLog | None = None,
) -> Pipeline:
    """The real pipeline: fastText, scope gate, model A backend, handlers, model B (Groq).

    Needs the `ml` group (embeddings for the scope gate; transformers for qwen_lora).
    """
    from travel_agent.core.llm_client import LLMClient
    from travel_agent.gate.language_id import get_language_identifier
    from travel_agent.gate.scope_gate import get_scope_gate
    from travel_agent.handlers import default_handlers
    from travel_agent.understanding.factory import build_understander

    settings = get_settings()
    understander, info = build_understander(backend, call_log=call_log)
    extra: dict[str, Any] = {}
    if today is not None:
        extra["today"] = today
    deps = PipelineDeps(
        language_id=get_language_identifier(),
        scope_gate=get_scope_gate(),
        understander=understander,
        handlers=default_handlers(),
        http=httpx2.AsyncClient(timeout=settings.handlers.timeout_s),
        llm=LLMClient.from_settings("generation", call_log=call_log),
        understanding_info=info.as_dict(),
        stage_timeout_s=settings.serving.stage_timeout_s,
        **extra,
    )
    return Pipeline(deps)
