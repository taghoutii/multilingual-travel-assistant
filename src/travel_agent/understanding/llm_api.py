"""gpt-oss-120b parser through the OpenAI-compatible API (Groq), zero-shot with the shared prompt.

JSON mode (`response_format: json_object`): no schema is sent; the output is checked after
generation by `parse_output` (JSON, Pydantic `ParsedQuery`, per-subcategory slot rule), the same
check as local Qwen, and failures count as invalid. Output cap: settings
max_output_tokens.understanding (includes reasoning tokens). A daily-limit stop
(`DailyLimitReached`) is not caught here: the run stops and resumes later.
"""

from __future__ import annotations

import time

import openai

from travel_agent.core.api_log import ApiCallLog
from travel_agent.core.config import get_settings
from travel_agent.core.llm_client import LLMClient, LLMEmptyResponseError
from travel_agent.understanding.base import Prediction, Understander
from travel_agent.understanding.prompt import InvalidOutputError, build_messages, parse_output


class ApiUnderstander(Understander):
    name = "gpt_oss"
    output_mode = "json_object"  # run identity: no schema enforced at generation

    def __init__(
        self,
        client: LLMClient,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.client = client
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.served_models: set[str] = set()  # model names returned by the API

    @classmethod
    def from_settings(
        cls, role: str = "understanding_api", call_log: ApiCallLog | None = None
    ) -> ApiUnderstander:
        settings = get_settings()
        cfg = settings.understanding
        return cls(
            LLMClient.from_settings(role, call_log=call_log),
            cfg.api_reasoning_effort,
            settings.max_output_tokens["understanding"],
        )

    async def predict(self, text: str, feedback: str | None = None) -> Prediction:
        extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else None
        start = time.perf_counter()
        try:
            result = await self.client.chat(
                build_messages(text, feedback),
                response_format={"type": "json_object"},
                max_tokens=self.max_tokens,
                extra_body=extra,
                stage="understanding",
            )
        except (openai.APIError, LLMEmptyResponseError) as error:
            latency = (time.perf_counter() - start) * 1000
            return Prediction(None, False, "", latency, error=f"api_error: {error}")
        self.served_models.add(result.model)
        try:
            parsed = parse_output(result.content)
            valid, error_text = True, None
        except InvalidOutputError as error:
            parsed, valid, error_text = None, False, str(error)
        return Prediction(
            parsed,
            valid,
            result.content,
            result.latency_ms,
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            error_text,
        )
