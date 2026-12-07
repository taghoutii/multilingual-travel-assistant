"""Offline stand-ins for the pipeline's models and services (unit and e2e tests).

- `predictor_for`: a fastText-like predictor; the real LanguageIdentifier rules run on top of it.
- `FakeScopeGate`: rejects messages containing a listed word.
- `ScriptedUnderstander`: returns scripted ParsedQuery JSON per input text.
- `FakeLLM`: model B; records every call and answers through a responder function.
- `FakeServices`: OpenWeatherMap + ExchangeRate-API behind an httpx2 MockTransport.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import httpx2

from travel_agent.core.config import Secrets
from travel_agent.core.llm_client import ChatResult, Message, TokenUsage
from travel_agent.gate.language_id import LanguageIdentifier
from travel_agent.gate.scope_gate import ScopeDecision
from travel_agent.understanding.base import Prediction, Understander
from travel_agent.understanding.prompt import InvalidOutputError, compact_json, parse_output

TODAY = date(2026, 12, 1)
_ARABIC = re.compile(r"[ء-ي]")


def predictor_for(
    overrides: dict[str, list[tuple[str, float]]] | None = None,
) -> Callable[[str], list[tuple[str, float]]]:
    """Arabic letters -> ar; a few French words -> fr; else en (overrides by exact text)."""
    table = overrides or {}
    french = {
        "je",
        "un",
        "une",
        "vol",
        "pour",
        "le",
        "la",
        "et",
        "météo",
        "hôtel",
        "des",
        "à",
        "depuis",
        "décembre",
        "voudrais",
        "demain",
        "veux",
    }

    def predict(text: str) -> list[tuple[str, float]]:
        if text in table:
            return table[text]
        if _ARABIC.search(text):
            return [("ar", 0.97), ("fa", 0.01)]
        words = set(re.findall(r"\w+", text.lower()))
        if len(words & french) >= 2:
            return [("fr", 0.93), ("en", 0.04)]
        return [("en", 0.92), ("fr", 0.03)]

    return predict


def language_identifier(
    overrides: dict[str, list[tuple[str, float]]] | None = None,
) -> LanguageIdentifier:
    return LanguageIdentifier(predictor_for(overrides), 0.85, 0.5)


class FakeScopeGate:
    def __init__(self, rejected_words: Sequence[str] = ()) -> None:
        self.rejected = [w.lower() for w in rejected_words]
        self.seen: list[str] = []

    def decide(self, text: str) -> ScopeDecision:
        self.seen.append(text)
        out = any(w in text.lower() for w in self.rejected)
        return ScopeDecision(in_scope=not out, score=-0.5 if out else 0.3, threshold=-0.0147)


class ScriptedUnderstander(Understander):
    """Answers from a script: input text -> list of raw outputs (one per call, last repeats)."""

    def __init__(self, script: dict[str, list[Any]], name: str = "qwen_lora") -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.name = name
        self.calls: list[tuple[str, str | None]] = []

    async def predict(self, text: str, feedback: str | None = None) -> Prediction:
        self.calls.append((text, feedback))
        if text not in self.script:
            raise AssertionError(f"no scripted understanding for {text!r}")
        outputs = self.script[text]
        raw = outputs.pop(0) if len(outputs) > 1 else outputs[0]
        raw_text = raw if isinstance(raw, str) else compact_json(raw)
        try:
            parsed = parse_output(raw_text)
        except InvalidOutputError as error:
            return Prediction(None, False, raw_text, 12.0, 1300, 20, str(error))
        return Prediction(parsed, True, raw_text, 12.0, 1300, 20)


def req(subcategory: str, **entities: Any) -> dict[str, Any]:
    return {"subcategory": subcategory, "entities": entities}


def parsed(*requests: dict[str, Any]) -> dict[str, Any]:
    return {"requests": list(requests)}


@dataclass
class FakeLLM:
    """Model B. `responder(messages, stage) -> str`; raise from it to simulate failures."""

    responder: Callable[[Sequence[Message], str], str] | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def chat(
        self,
        messages: Sequence[Message],
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        stage: str = "llm",
    ) -> ChatResult:
        self.calls.append(
            {
                "messages": list(messages),
                "stage": stage,
                "max_tokens": max_tokens,
                "extra_body": extra_body,
            }
        )
        content = self.responder(messages, stage) if self.responder else f"[{stage} answer]"
        usage = TokenUsage(prompt_tokens=500, completion_tokens=80, total_tokens=580)
        return ChatResult(content, "openai/gpt-oss-120b", usage, 25.0, 1, "stop")

    def stage_calls(self, stage: str) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["stage"] == stage]

    def payload(self, index: int = -1) -> dict[str, Any]:
        """The JSON user message of a generation call."""
        call = self.stage_calls("generation")[index]
        data: dict[str, Any] = json.loads(call["messages"][-1]["content"])
        return data


def secrets() -> Secrets:
    return Secrets(
        _env_file=None,
        openweather_api_key="owm-test-key",
        exchangerate_api_key="er-test-key",
    )


def _forecast_body(today: date, days: int = 5, offset_s: int = 0) -> dict[str, Any]:
    start = datetime.combine(today, time(0), tzinfo=UTC)
    entries = []
    for step in range(days * 8):
        moment = start + timedelta(hours=3 * step)
        entries.append(
            {
                "dt": int(moment.timestamp()),
                "main": {
                    "temp": 14.0 + step % 8,
                    "temp_min": 12.0 + step % 8,
                    "temp_max": 16.0 + step % 8,
                    "humidity": 70,
                },
                "weather": [{"main": "Clouds", "description": "scattered clouds"}],
                "wind": {"speed": 4.0},
                "pop": 0.2,
            }
        )
    return {"list": entries, "city": {"timezone": offset_s}}


CURRENT_WEATHER = {
    "main": {"temp": 17.4, "feels_like": 16.9, "humidity": 60},
    "weather": [{"main": "Clear", "description": "clear sky"}],
    "wind": {"speed": 3.0},
    "timezone": 0,
}

RATES = {("EUR", "TND"): 3.38, ("USD", "EUR"): 0.92, ("TND", "EUR"): 0.296, ("EUR", "USD"): 1.09}


class FakeServices:
    """OpenWeatherMap and ExchangeRate-API. `fail` maps a service name to HTTP statuses to
    return first (e.g. {"exchangerate": [500, 500]})."""

    def __init__(self, today: date = TODAY, fail: dict[str, list[int]] | None = None) -> None:
        self.today = today
        self.fail = {k: list(v) for k, v in (fail or {}).items()}
        self.requests: list[httpx2.Request] = []

    def _maybe_fail(self, service: str) -> httpx2.Response | None:
        queue = self.fail.get(service)
        if queue:
            return httpx2.Response(queue.pop(0), json={"error": "simulated"})
        return None

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        url = request.url
        if url.host == "api.openweathermap.org":
            failure = self._maybe_fail("openweathermap")
            if failure is not None:
                return failure
            if url.path.endswith("/weather"):
                return httpx2.Response(200, json=CURRENT_WEATHER)
            return httpx2.Response(200, json=_forecast_body(self.today))
        if url.host == "v6.exchangerate-api.com":
            failure = self._maybe_fail("exchangerate")
            if failure is not None:
                return failure
            parts = url.path.strip("/").split("/")  # v6/<key>/pair/<from>/<to>/<amount>
            base, target, amount = parts[3], parts[4], float(parts[5])
            rate = RATES.get((base, target))
            if rate is None:
                return httpx2.Response(
                    404, json={"result": "error", "error-type": "unsupported-code"}
                )
            return httpx2.Response(
                200,
                json={
                    "result": "success",
                    "conversion_rate": rate,
                    "conversion_result": round(rate * amount, 4),
                    "time_last_update_utc": "Tue, 01 Dec 2026 00:00:01 +0000",
                },
            )
        raise AssertionError(f"unexpected HTTP call: {url}")

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))

    def calls_to(self, host: str) -> list[httpx2.Request]:
        return [r for r in self.requests if r.url.host == host]


@dataclass
class Harness:
    pipeline: Any  # travel_agent.pipeline.pipeline.Pipeline
    llm: FakeLLM
    services: FakeServices
    gate: FakeScopeGate
    understander: ScriptedUnderstander

    async def turn(self, message: str, session: str = "s1") -> Any:
        return await self.pipeline.run_turn(session, message)


def make_pipeline(
    script: dict[str, list[Any]],
    *,
    llm: FakeLLM | None = None,
    services: FakeServices | None = None,
    rejected_words: Sequence[str] = (),
    lang_overrides: dict[str, list[tuple[str, float]]] | None = None,
    fallback_script: dict[str, list[Any]] | None = None,
    today: date = TODAY,
) -> Harness:
    """The real pipeline (stages, normalization, dialogue state, router, handlers, generation)
    with every model and API replaced by an offline fake."""
    from travel_agent.handlers import default_handlers
    from travel_agent.pipeline.pipeline import Pipeline
    from travel_agent.pipeline.stages import PipelineDeps
    from travel_agent.understanding.robust import RobustUnderstander

    llm = llm or FakeLLM()
    services = services or FakeServices(today)
    gate = FakeScopeGate(rejected_words)
    primary = ScriptedUnderstander(script)
    fallback = ScriptedUnderstander(fallback_script, name="gpt_oss") if fallback_script else None
    deps = PipelineDeps(
        language_id=language_identifier(lang_overrides),
        scope_gate=gate,
        understander=RobustUnderstander(primary, fallback, retries=1),
        handlers=default_handlers(),
        http=services.client(),
        llm=llm,
        secrets=secrets(),
        today=lambda: today,
        understanding_info={"backend": "qwen_lora", "primary": "qwen_lora", "device": "cpu"},
    )
    return Harness(Pipeline(deps), llm, services, gate, primary)


def stage(response: Any, name: str) -> Any:
    """The trace entry of a stage (fails if the stage did not run)."""
    for entry in response.trace:
        if entry.stage == name:
            return entry
    raise AssertionError(f"stage {name} not in trace: {[s.stage for s in response.trace]}")
