"""gpt-oss parser over a mocked Groq endpoint (no network)."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from travel_agent.core.llm_client import LLMClient
from travel_agent.understanding.llm_api import ApiUnderstander, response_format
from travel_agent.understanding.prompt import system_prompt
from travel_agent.understanding.schema import decoding_schema


def completion(content: str) -> dict[str, Any]:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "openai/gpt-oss-120b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1300, "completion_tokens": 40, "total_tokens": 1340},
    }


def make(handler: Any, mode: str = "strict") -> ApiUnderstander:
    async def no_sleep(_: float) -> None:
        return None

    client = LLMClient(
        base_url="https://api.groq.test/openai/v1",
        api_key="k",
        model="openai/gpt-oss-120b",
        temperature=0.0,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        sleep=no_sleep,
    )
    return ApiUnderstander(client, mode=mode, reasoning_effort="low")


async def test_request_payload_and_valid_answer() -> None:
    seen: list[dict[str, Any]] = []
    answer = (
        '{"requests":[{"subcategory":"weather",'
        '"entities":{"destination":"Rome","date_start":null}}]}'
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return httpx2.Response(200, json=completion(answer))

    prediction = await make(handler).predict("météo à Rome")
    body = seen[0]
    assert body["temperature"] == 0.0
    assert body["reasoning_effort"] == "low"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][0]["content"] == system_prompt()
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"] == decoding_schema(strict=True)
    assert prediction.valid_json is True
    assert prediction.parsed is not None
    assert prediction.parsed.requests[0].entities.destination == "Rome"
    assert (prediction.input_tokens, prediction.output_tokens) == (1300, 40)


async def test_invalid_answer_is_reported_not_raised() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=completion('{"requests": ['))

    prediction = await make(handler).predict("x")
    assert prediction.parsed is None and prediction.valid_json is False
    assert prediction.error is not None and "not valid JSON" in prediction.error
    assert prediction.raw == '{"requests": ['


async def test_api_error_is_reported() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json={"error": {"message": "bad schema"}})

    prediction = await make(handler).predict("x")
    assert prediction.parsed is None and prediction.valid_json is False
    assert prediction.error is not None and prediction.error.startswith("api_error")


async def test_parse_raises_on_invalid_output() -> None:
    from travel_agent.understanding.prompt import InvalidOutputError

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=completion("nope"))

    with pytest.raises(InvalidOutputError):
        await make(handler).parse("x")


def test_response_format_modes() -> None:
    assert response_format("json_object") == {"type": "json_object"}
    best = response_format("best_effort")["json_schema"]
    assert best["strict"] is False and best["schema"] == decoding_schema()
