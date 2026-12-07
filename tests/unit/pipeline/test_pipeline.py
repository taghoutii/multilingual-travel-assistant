from __future__ import annotations

import asyncio
import time
from typing import Any

from tests.fakes import make_pipeline, parsed, req, stage
from travel_agent.core.config import load_settings
from travel_agent.core.schemas import HandlerResult
from travel_agent.handlers.base import HandlerContext, result
from travel_agent.normalization.normalize import NormalizedRequest
from travel_agent.pipeline.context import TurnContext
from travel_agent.pipeline.pipeline import STAGES
from travel_agent.pipeline.stages import PipelineDeps
from travel_agent.pipeline.templates import get_templates
from travel_agent.understanding.factory import memory_mb


def test_stage_order() -> None:
    assert [s.__name__ for s in STAGES] == [
        "language_id",
        "scope_gate",
        "understanding",
        "normalization",
        "dialogue_state",
        "routing",
        "handlers",
        "generation",
    ]


async def test_handlers_run_concurrently() -> None:
    class Slow:
        name = "policy"

        async def handle(self, request: NormalizedRequest, ctx: HandlerContext) -> HandlerResult:
            await asyncio.sleep(0.3)
            return result(request, "ok", {"document": "x"}, "policy:test")

    text = "baggage, insurance and payment?"
    h = make_pipeline(
        {text: [parsed(req("flight_baggage"), req("travel_insurance"), req("payment_info"))]}
    )
    h.pipeline.deps.handlers["policy"] = Slow()
    start = time.perf_counter()
    response = await h.turn(text)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.6, "three 0.3 s handlers must overlap"
    assert len(stage(response, "handlers").details["results"]) == 3


async def test_a_crashing_stage_still_answers() -> None:
    async def broken(ctx: TurnContext, deps: PipelineDeps) -> TurnContext:
        raise RuntimeError("boom")

    h = make_pipeline({})
    h.pipeline.stages = [STAGES[0], broken]
    response = await h.turn("hello")
    assert response.answer == get_templates().service_unavailable["en"]
    assert response.trace[-1].status == "error"
    assert "RuntimeError: boom" in response.trace[-1].details["error"]


async def test_trace_records_model_a_details() -> None:
    text = "weather in Rome"
    h = make_pipeline({text: [parsed(req("weather", destination="Rome"))]})
    response = await h.turn(text)
    details: dict[str, Any] = stage(response, "understanding").details
    assert details["backend"]["backend"] == "qwen_lora"
    assert details["path"] == "primary" and details["model_latency_ms"] == 12.0
    assert set(details["memory"]) <= {"rss_mb", "peak_rss_mb"}
    assert details["parsed"] == {
        "requests": [{"subcategory": "weather", "entities": {"destination": "Rome"}}]
    }


def test_session_language_is_kept_between_turns() -> None:
    h = make_pipeline({})
    # unscripted: the understanding stage fails, the language is still saved
    asyncio.run(h.turn("bonjour je veux un vol"))
    assert h.pipeline.deps.store.load("s1").lang == "fr"


def test_backend_setting() -> None:
    cfg = load_settings().understanding
    assert cfg.backend == "gpt_oss"  # demo setting; qwen_lora is the production design
    assert cfg.adapter == "pinatcha/travel-agent-qwen3-lora"
    assert cfg.adapter_revision is not None and len(cfg.adapter_revision) == 40


def test_memory_measure_shape() -> None:
    assert set(memory_mb()) == {"rss_mb", "peak_rss_mb"}
