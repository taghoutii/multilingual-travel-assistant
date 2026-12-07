"""FastAPI /chat and /health with the offline pipeline (fakes): no network, no real model."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeLLM, Harness, make_pipeline, parsed, req
from travel_agent.core.config import Settings, load_settings
from travel_agent.core.rate_limit import DailyLimitReached
from travel_agent.pipeline.context import StageTrace, TurnContext
from travel_agent.pipeline.pipeline import STAGES
from travel_agent.pipeline.stages import PipelineDeps
from travel_agent.pipeline.templates import get_templates
from travel_agent.serving.api import create_app
from travel_agent.serving.service import ChatService
from travel_agent.serving.trace_view import summarize
from travel_agent.understanding.base import Prediction, Understander

UNAVAILABLE = get_templates().service_unavailable

SCRIPT: dict[str, list[Any]] = {
    "weather in Rome": [parsed(req("weather", destination="Rome"))],
    "and the weather there?": [parsed(req("weather"))],
    "I want a hotel in Rome": [parsed(req("hotel_search", destination="Rome"))],
    "I want a hotel in Rome\nfrom December 10 to December 12": [
        parsed(
            req(
                "hotel_search",
                destination="Rome",
                date_start="December 10",
                date_end="December 12",
            )
        )
    ],
}


def settings(**serving: Any) -> Settings:
    base = load_settings()
    turn_log = base.serving.turn_log.model_copy(update={"enabled": False})
    return base.model_copy(
        update={"serving": base.serving.model_copy(update={"turn_log": turn_log, **serving})}
    )


def client_for(harness: Harness, cfg: Settings | None = None) -> TestClient:
    app = create_app(lambda: harness.pipeline, settings=cfg or settings(), with_ui=False)
    return TestClient(app)


@pytest.fixture
def harness() -> Harness:
    return make_pipeline(SCRIPT)


@pytest.fixture
def client(harness: Harness) -> Iterator[TestClient]:
    with client_for(harness) as c:
        yield c


def chat(client: TestClient, message: str, session: str = "s1") -> dict[str, Any]:
    res = client.post("/chat", json={"session_id": session, "message": message})
    assert res.status_code == 200, res.text
    body: dict[str, Any] = res.json()
    return body


def stages(body: dict[str, Any]) -> list[str]:
    return [entry["stage"] for entry in body["trace"]]


# ---- health and one turn --------------------------------------------------------------------


def test_health_reports_the_backend_from_settings(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "backend": load_settings().understanding.backend}


def test_one_full_turn(client: TestClient, harness: Harness) -> None:
    body = chat(client, "weather in Rome")
    assert body["reply"] == "[generation answer]"
    assert body["language"] == "en"
    assert stages(body) == [s.__name__ for s in STAGES]
    handlers = next(e for e in body["trace"] if e["stage"] == "handlers")
    assert handlers["details"]["results"][0]["status"] == "ok"
    assert len(harness.llm.stage_calls("generation")) == 1


def test_invalid_request_is_rejected(client: TestClient) -> None:
    assert client.post("/chat", json={"session_id": "s1", "message": ""}).status_code == 422


# ---- sessions -------------------------------------------------------------------------------


def test_sessions_are_isolated(client: TestClient) -> None:
    chat(client, "weather in Rome", session="a")
    # same session: the destination is carried over
    same = chat(client, "and the weather there?", session="a")
    assert same["reply"] == "[generation answer]"
    # another session knows nothing about Rome: it is asked for the city
    other = chat(client, "and the weather there?", session="b")
    assert other["reply"] == get_templates().question("en", [("weather", ["destination"])])


def test_clarification_follow_up_across_two_calls(client: TestClient, harness: Harness) -> None:
    first = chat(client, "I want a hotel in Rome")
    assert first["reply"] == get_templates().question(
        "en", [("hotel_search", ["date_start", "date_end"])]
    )
    assert stages(first)[-1] == "dialogue_state"
    second = chat(client, "from December 10 to December 12")
    assert second["reply"] == "[generation answer]"
    # model A read the pending text + the reply as one message
    assert harness.understander.calls[-1][0] == (
        "I want a hotel in Rome\nfrom December 10 to December 12"
    )
    hotel = harness.llm.payload()["results"][0]
    assert hotel["status"] == "ok" and hotel["subcategory"] == "hotel_search"


async def test_turns_of_one_session_never_overlap() -> None:
    class SlowGeneration:
        def __init__(self) -> None:
            self.running = 0
            self.max_running = 0

        async def __call__(self, ctx: TurnContext, deps: PipelineDeps) -> TurnContext:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
            await asyncio.sleep(0.2)
            self.running -= 1
            ctx.answer = "done"
            return ctx

    h = make_pipeline(SCRIPT)
    slow = SlowGeneration()
    slow.__name__ = "generation"  # type: ignore[attr-defined]
    h.pipeline.stages = [*STAGES[:-1], slow]
    service = ChatService(h.pipeline, settings().serving)
    await asyncio.gather(*(service.chat("same", "weather in Rome") for _ in range(2)))
    assert slow.max_running == 1
    start = time.perf_counter()
    await asyncio.gather(service.chat("x", "weather in Rome"), service.chat("y", "weather in Rome"))
    assert slow.max_running == 2 and time.perf_counter() - start < 0.35


# ---- graceful errors ------------------------------------------------------------------------


def test_a_failing_stage_returns_the_polite_reply_with_status_200(harness: Harness) -> None:
    async def broken(ctx: TurnContext, deps: PipelineDeps) -> TurnContext:
        raise RuntimeError("boom")

    harness.pipeline.stages = [*STAGES[:3], broken]
    with client_for(harness) as c:
        body = chat(c, "weather in Rome")
    assert body["reply"] == UNAVAILABLE["en"]
    assert body["trace"][-1]["status"] == "error"
    assert body["trace"][-1]["details"]["error"] == "RuntimeError: boom"


def test_a_stage_timeout_returns_the_polite_reply(harness: Harness) -> None:
    async def stuck(ctx: TurnContext, deps: PipelineDeps) -> TurnContext:
        await asyncio.sleep(5)
        return ctx

    harness.pipeline.stages = [*STAGES[:3], stuck]
    harness.pipeline.deps.stage_timeout_s = 0.05
    with client_for(harness) as c:
        body = chat(c, "weather in Rome")
    assert body["reply"] == UNAVAILABLE["en"]
    assert body["trace"][-1]["details"]["error"] == "TimeoutError: stage exceeded 0.05 s"


def _rate_limit_error() -> openai.RateLimitError:
    request = httpx2.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx2.Response(429, request=request, json={"error": "rate limit"})
    return openai.RateLimitError("Rate limit reached", response=response, body=None)


def test_groq_rate_limit_in_model_a_returns_the_polite_reply(harness: Harness) -> None:
    class RateLimited(Understander):
        name = "gpt_oss"

        async def predict(self, text: str, feedback: str | None = None) -> Prediction:
            raise _rate_limit_error()

    harness.pipeline.deps.understander = RateLimited()
    with client_for(harness) as c:
        body = chat(c, "météo à Rome demain pour le voyage", session="fr")
    assert body["reply"] == UNAVAILABLE["fr"] and body["language"] == "fr"
    assert body["trace"][-1]["stage"] == "understanding"
    assert body["trace"][-1]["details"]["error"].startswith("RateLimitError")


def test_groq_daily_limit_in_model_b_returns_the_polite_reply() -> None:
    def responder(messages: Any, stage: str) -> str:
        raise DailyLimitReached("groq", "requests_per_day")

    h = make_pipeline(SCRIPT, llm=FakeLLM(responder))
    with client_for(h) as c:
        body = chat(c, "weather in Rome")
    assert body["reply"] == UNAVAILABLE["en"]
    assert "DailyLimitReached" in body["trace"][-1]["details"]["error"]


def test_an_error_outside_the_stages_still_answers(harness: Harness) -> None:
    async def crash(session_id: str, message: str) -> Any:
        raise RuntimeError("store down")

    harness.pipeline.run_turn = crash
    with client_for(harness) as c:
        body = chat(c, "weather in Rome")
    assert body["reply"] == UNAVAILABLE["en"]
    assert body["trace"] == [
        {
            "stage": "pipeline",
            "status": "error",
            "latency_ms": body["trace"][0]["latency_ms"],
            "details": {"error": "RuntimeError: store down"},
        }
    ]


# ---- session expiry -------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def test_idle_sessions_expire_and_the_count_is_capped() -> None:
    from travel_agent.pipeline.dialogue_state import SessionStore

    h = make_pipeline(SCRIPT)
    clock = Clock()
    h.pipeline.deps.store = SessionStore(clock=clock)
    service = ChatService(h.pipeline, settings(session_idle_minutes=60, max_sessions=2).serving)

    await service.chat("a", "weather in Rome")
    clock.now = 61 * 60  # "a" has been idle for 61 minutes
    await service.chat("b", "weather in Rome")
    assert "a" not in h.pipeline.deps.store and "b" in h.pipeline.deps.store
    # "a" starts again from scratch: Rome is no longer known
    again = await service.chat("a", "and the weather there?")
    assert again.answer == get_templates().question("en", [("weather", ["destination"])])

    clock.now += 1
    await service.chat("c", "weather in Rome")  # third session: the least recently used goes
    assert service.session_count == 2
    assert "b" not in h.pipeline.deps.store
    assert {"a", "c"} <= {sid for sid in ("a", "b", "c") if sid in h.pipeline.deps.store}


def test_prune_keeps_a_session_whose_turn_is_running() -> None:
    from travel_agent.pipeline.context import SessionState
    from travel_agent.pipeline.dialogue_state import SessionStore

    clock = Clock()
    store = SessionStore(clock=clock)
    store.save("busy", SessionState())
    store.save("idle", SessionState())
    clock.now = 10_000
    assert store.prune(3600, 10, keep={"busy"}) == ["idle"]
    assert "busy" in store


# ---- turn log -------------------------------------------------------------------------------


async def test_each_turn_is_appended_to_the_turn_log(tmp_path: Path) -> None:
    h = make_pipeline(SCRIPT)
    cfg = load_settings().serving
    on = cfg.model_copy(update={"turn_log": cfg.turn_log.model_copy(update={"enabled": True})})
    service = ChatService(h.pipeline, on, root=tmp_path)
    await service.chat("s1", "weather in Rome")
    await service.chat("s1", "and the weather there?")
    lines = (tmp_path / cfg.turn_log.path).read_text("utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == 2
    assert set(rows[0]) == {"timestamp", "session_id", "message", "reply", "language", "trace"}
    assert rows[1]["message"] == "and the weather there?" and rows[1]["language"] == "en"
    assert rows[0]["trace"][0]["stage"] == "language_id"


async def test_turn_log_switch_off_writes_nothing(tmp_path: Path) -> None:
    service = ChatService(make_pipeline(SCRIPT).pipeline, settings().serving, root=tmp_path)
    await service.chat("s1", "weather in Rome")
    assert not any(tmp_path.iterdir())


# ---- trace view and UI ----------------------------------------------------------------------


async def test_trace_summary() -> None:
    h = make_pipeline(SCRIPT)
    response = await h.turn("weather in Rome")
    view = summarize(response.trace)
    assert view["language"]["lang"] == "en"
    assert view["scope_gate"] == {"in_scope": True, "score": 0.3, "threshold": -0.0147}
    assert view["intents"] == ["weather"] and view["understanding_path"] == "primary"
    assert view["handlers"][0]["status"] == "ok"
    assert [s["stage"] for s in view["stages"]] == [s.__name__ for s in STAGES]
    assert "errors" not in view
    error = StageTrace(stage="x", status="error", latency_ms=1, details={"error": "e"})
    failed = summarize([error])
    assert failed["errors"] == [{"stage": "x", "error": "e"}]


def test_ui_is_mounted(harness: Harness) -> None:
    app = create_app(lambda: harness.pipeline, settings=settings(), with_ui=True)
    with TestClient(app) as c:
        root = c.get("/", follow_redirects=False)
        assert root.status_code in (302, 307) and root.headers["location"] == "/ui"
        assert c.get("/ui/").status_code == 200
        assert c.get("/health").json()["status"] == "ok"


def test_rtl_display_for_arabic() -> None:
    from travel_agent.pipeline.context import TurnResponse
    from travel_agent.serving.ui import display_reply, display_user

    assert display_reply(TurnResponse(answer="مرحبا", language="ar")).startswith('<div dir="rtl"')
    assert display_reply(TurnResponse(answer="Hello", language="en")) == "Hello"
    assert display_user("أريد فندقا").startswith('<div dir="rtl"')


def test_stage_chips_in_the_summary() -> None:
    def entry(stage: str, status: str, **details: Any) -> StageTrace:
        return StageTrace(stage=stage, status=status, latency_ms=1.0, details=details)

    trace = [
        entry("language_id", "ok"),
        entry("scope_gate", "stop", in_scope=False),  # off-topic refusal
        entry("understanding", "stop", path="failed", error="invalid output"),
        entry("dialogue_state", "stop", missing_slots={"0": ["destination"]}),
        entry("generation", "error", error="RuntimeError: boom"),
    ]
    chips = {s["stage"]: s["chip"] for s in summarize(trace)["stages"]}
    assert chips == {
        "language_id": "ok",
        "scope_gate": "refusal",
        "understanding": "error",
        "dialogue_state": "clarification",
        "generation": "error",
    }


async def test_stage_chips_of_real_turns() -> None:
    h = make_pipeline(SCRIPT, rejected_words=["laptop"])
    ok = summarize((await h.turn("weather in Rome", session="a")).trace)
    assert {s["chip"] for s in ok["stages"]} == {"ok"}
    ask = summarize((await h.turn("I want a hotel in Rome", session="b")).trace)
    last = ask["stages"][-1]
    assert (last["stage"], last["chip"]) == ("dialogue_state", "clarification")
    off = summarize((await h.turn("recommend a laptop", session="c")).trace)
    assert off["stages"][-1]["chip"] == "refusal"


def test_panel_html_escapes_and_colours_chips() -> None:
    from travel_agent.serving.ui import render_panel

    assert "Send a message" in render_panel(None)
    html = render_panel(
        {
            "total_latency_ms": 1234.5,
            "stages": [
                {"stage": "scope_gate", "status": "ok", "latency_ms": 12.0, "chip": "ok"},
                {
                    "stage": "dialogue_state",
                    "status": "stop",
                    "latency_ms": 3.0,
                    "chip": "clarification",
                },
            ],
            "language": {"lang": "fr", "supported": True, "confidence": 0.93},
            "intents": ["hotel_search"],
            "handlers": [{"subcategory": "weather", "status": "error", "source": "<b>x</b>"}],
            "errors": [{"stage": "handlers", "error": "<script>alert(1)</script>"}],
        }
    )
    assert '<span class="dta-chip ok">Scope' in html
    assert '<span class="dta-chip clarification">Dialogue' in html
    assert "French (0.93)" in html and "hotel_search" in html
    assert "<script>" not in html and "&lt;script&gt;" in html and "<b>x</b>" not in html
