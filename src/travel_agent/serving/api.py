"""FastAPI app: POST /chat, GET /health, and the Gradio chat UI mounted at /ui.

Run: `uv run --group ml uvicorn travel_agent.serving.api:app --port 8000`, then open
http://127.0.0.1:8000/ (redirects to the UI in light mode). The pipeline is built once at
startup (lifespan); sessions live in memory (see service.py for expiry,
per-session locks, graceful errors and the turn log).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from travel_agent.core.config import Settings, get_settings
from travel_agent.core.logging_setup import setup_logging
from travel_agent.pipeline.context import StageTrace
from travel_agent.pipeline.pipeline import Pipeline
from travel_agent.serving.service import ChatService

UI_PATH = "/ui"
UI_ENTRY = f"{UI_PATH}?__theme=light"  # the design is light mode only

PipelineFactory = Callable[[], Pipeline]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    reply: str
    language: Literal["fr", "en", "ar"] | None
    trace: list[StageTrace]


def default_pipeline() -> Pipeline:
    """The real pipeline (fastText, scope gate, model A backend from settings, model B)."""
    from travel_agent.core.api_log import ApiCallLog
    from travel_agent.pipeline.pipeline import build_pipeline

    call_log = ApiCallLog.for_run(f"serve_{datetime.now(UTC):%Y%m%dT%H%M%S}")
    return build_pipeline(call_log=call_log)


def create_app(
    pipeline_factory: PipelineFactory = default_pipeline,
    *,
    settings: Settings | None = None,
    with_ui: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(cfg.log_level)
        pipeline = await asyncio.to_thread(pipeline_factory)  # loading models blocks
        app.state.service = ChatService(pipeline, cfg.serving)
        try:
            yield
        finally:
            app.state.service = None
            await pipeline.aclose()

    app = FastAPI(title="Demo Travel Agency assistant", lifespan=lifespan)
    app.state.service = None

    def service_of(request: Request) -> ChatService | None:
        service: ChatService | None = request.app.state.service
        return service

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        ready = service_of(request) is not None
        body = {
            "status": "ok" if ready else "loading",
            "backend": cfg.understanding.backend,
        }
        return JSONResponse(body, status_code=200 if ready else 503)

    @app.post("/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, request: Request) -> ChatResponse | JSONResponse:
        service = service_of(request)
        if service is None:
            return JSONResponse({"detail": "the assistant is still loading"}, status_code=503)
        response = await service.chat(body.session_id, body.message)
        return ChatResponse(reply=response.answer, language=response.language, trace=response.trace)

    if with_ui:
        from travel_agent.serving.ui import mount_ui

        @app.get("/", include_in_schema=False)
        async def root() -> RedirectResponse:
            return RedirectResponse(UI_ENTRY)

        app = mount_ui(app, UI_PATH)
    return app


app = create_app()
