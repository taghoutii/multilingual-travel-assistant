"""RAGAS judge wiring with a fake chat client (offline). The ragas metrics need the `eval` group."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

import httpx2
import openai
import pytest
from pydantic import BaseModel

from travel_agent.core.llm_client import ChatResult, TokenUsage
from travel_agent.eval.ragas_eval import (
    Judge,
    JudgeOutputError,
    context_for,
    contexts_for,
)


class Verdict(BaseModel):
    statements: list[str]


class FakeClient:
    def __init__(self, replies: Sequence[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def chat(self, messages: Sequence[dict[str, str]], **kwargs: Any) -> ChatResult:
        self.calls.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        return ChatResult(reply, "gemini", usage, 1.0, 1, "stop")


def _bad_request(message: str) -> openai.BadRequestError:
    response = httpx2.Response(400, request=httpx2.Request("POST", "https://x"))
    return openai.BadRequestError(message, response=response, body=None)


def test_judge_validates_and_sends_settings() -> None:
    client = FakeClient(['```json\n{"statements": ["a", "b"]}\n```'])
    out = asyncio.run(Judge(client, 2048, "minimal").generate("prompt", Verdict))
    assert out == Verdict(statements=["a", "b"])
    call = client.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["temperature"] == 0.0 and call["max_tokens"] == 2048
    assert call["extra_body"] == {"reasoning_effort": "minimal"}
    assert call["stage"] == "ragas_judge"
    assert '"statements"' in call["messages"][0]["content"]  # schema appended to the prompt


def test_judge_retries_once_with_the_validation_error() -> None:
    client = FakeClient(['{"wrong": 1}', '{"statements": []}'])
    assert asyncio.run(Judge(client, 100, None).generate("p", Verdict)) == Verdict(statements=[])
    assert "Invalid" in client.calls[1]["messages"][-1]["content"]
    with pytest.raises(JudgeOutputError):
        asyncio.run(Judge(FakeClient(["{}", "{}"]), 100, None).generate("p", Verdict))


def test_judge_falls_back_to_low_effort_when_refused() -> None:
    client = FakeClient([_bad_request("invalid reasoning_effort"), '{"statements": []}'])
    judge = Judge(client, 100, "minimal")
    asyncio.run(judge.generate("p", Verdict))
    assert judge.effort == "low" and judge.effort_fallback_used
    assert client.calls[1]["extra_body"] == {"reasoning_effort": "low"}
    with pytest.raises(openai.BadRequestError):  # other 400s are not swallowed
        asyncio.run(
            Judge(FakeClient([_bad_request("bad model")]), 100, "low").generate("p", Verdict)
        )


def test_context_is_the_handler_results() -> None:
    results = [
        {
            "subcategory": "weather",
            "status": "ok",
            "source": "s",
            "missing_slots": [],
            "data": {"t": 12},
        }
    ]
    assert json.loads(context_for(results)) == [
        {"subcategory": "weather", "status": "ok", "missing_slots": [], "data": {"t": 12}}
    ]


def test_contexts_are_query_results_and_topics() -> None:
    results = [{"subcategory": "weather", "status": "unsupported", "data": {}}]
    contexts = contexts_for("weather in Vienna?", results, ["flights", "hotels"])
    assert contexts[0] == "The user's message: weather in Vienna?"
    assert contexts[1] == context_for(results)
    assert contexts[2].endswith("help with (from its instructions): flights; hotels.")


def test_ragas_metrics_run_on_the_fake_judge() -> None:
    pytest.importorskip("ragas")
    from travel_agent.eval.ragas_eval import RagasScorer

    def responder(prompt: str) -> str:
        if "noncommittal" in prompt:
            return '{"question": "What is the weather in Rome?", "noncommittal": 0}'
        if '"verdict"' in prompt or "verdict" in prompt.lower():
            return (
                '{"statements": [{"statement": "Rome is 13 C.", "reason": "in data", '
                '"verdict": 1}]}'
            )
        return '{"statements": ["Rome is 13 C."]}'

    class Responder(FakeClient):
        async def chat(self, messages: Sequence[dict[str, str]], **kwargs: Any) -> ChatResult:
            self.replies = [responder(messages[0]["content"])]
            return await super().chat(messages, **kwargs)

    def embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    prompts: list[str] = []

    class Recorder(Responder):
        async def chat(self, messages: Sequence[dict[str, str]], **kwargs: Any) -> ChatResult:
            prompts.append(messages[0]["content"])
            return await super().chat(messages, **kwargs)

    judge = Judge(Recorder([]), 100, None)
    scorer = RagasScorer(judge, embed, strictness=1, topics={"en": ["flights", "weather"]})
    item = {
        "id": "x",
        "lang": "en",
        "text": "weather Rome?",
        "answer": "Rome is 13 C.",
        "handler_results": [{"subcategory": "weather", "status": "ok", "data": {"t": 13}}],
    }
    scores = asyncio.run(scorer.score(item))
    assert scores["faithfulness"] == pytest.approx(1.0)
    assert scores["answer_relevancy"] == pytest.approx(1.0)
    assert scores["error"] is None
    assert any("flights; weather" in prompt for prompt in prompts)  # topic list in the context
    assert any("The user's message: weather Rome?" in prompt for prompt in prompts)

    prompts.clear()
    only = asyncio.run(scorer.score(item, ("faithfulness",)))
    assert "answer_relevancy" not in only and not any("noncommittal" in p for p in prompts)
