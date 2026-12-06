"""Async chat client for OpenAI-compatible endpoints (Groq, Gemini).

SDK retries are disabled. Retryable failures (429, 5xx, timeouts) are retried here with
exponential backoff, honoring Retry-After; other 4xx errors and connection errors are raised at
once. Before each attempt the provider's pacer (core/rate_limit.py) waits until the call fits in
the requests/tokens per minute limits; a daily limit raises `DailyLimitReached` (never retried).
Every call is logged (JSON logs) and, when a run log is given, written to the run's API call
log (core/api_log.py). Latency is the final attempt's request only (measured from the client);
the time spent waiting for the pacer and retry backoff is logged apart (`wait_ms`). A call that
stops on its output cap (finish_reason "length") is logged as a warning.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx2
import openai
from openai import AsyncOpenAI

from travel_agent.core.api_log import ApiCallLog
from travel_agent.core.config import Secrets, Settings, get_secrets, get_settings
from travel_agent.core.logging_setup import get_logger
from travel_agent.core.rate_limit import (
    DailyLimitReached,
    Pacer,
    estimate_tokens,
    get_pacer,
    is_daily_limit_message,
)

logger = get_logger("llm_client")

Message = dict[str, str]
Sleep = Callable[[float], Awaitable[None]]


class LLMConfigError(RuntimeError):
    """The client cannot be built from settings (missing model or API key)."""


class LLMEmptyResponseError(RuntimeError):
    """The endpoint returned no message content."""


def _retry_reason(error: Exception) -> str | None:
    """Why an error is worth retrying ('429', '5xx', 'timeout'), or None if it is not."""
    if isinstance(error, openai.APITimeoutError):
        return "timeout"
    if isinstance(error, openai.APIStatusError):
        if error.status_code == 429:
            return "429"
        if error.status_code >= 500:
            return "5xx"
    return None


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int | None = None  # part of completion_tokens, when the provider reports it


@dataclass(frozen=True)
class ChatResult:
    content: str
    model: str
    usage: TokenUsage
    latency_ms: float
    attempts: int
    finish_reason: str | None = None


class LLMClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        provider: str = "unknown",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        backoff_base_s: float = 1.0,
        backoff_max_s: float = 20.0,
        http_client: httpx2.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
        pacer: Pacer | None = None,
        call_log: ApiCallLog | None = None,
    ) -> None:
        self.model = model
        self.provider = provider
        self.pacer = pacer
        self.call_log = call_log
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self._sleep = sleep
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout_s,
            max_retries=0,
            http_client=http_client,
        )

    @classmethod
    def from_settings(
        cls,
        role: str,
        *,
        settings: Settings | None = None,
        secrets: Secrets | None = None,
        http_client: httpx2.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
        call_log: ApiCallLog | None = None,
        pace: bool = True,
    ) -> LLMClient:
        """Build the client for a role in settings.yaml (e.g. 'generation', 'ragas_judge').

        `pace=True` attaches the provider's shared pacer (limits in settings.yaml).
        """
        settings = settings or get_settings()
        secrets = secrets or get_secrets()
        if role not in settings.models:
            raise LLMConfigError(f"unknown model role {role!r}")
        model_cfg = settings.models[role]
        if model_cfg.model is None:
            raise LLMConfigError(f"models.{role}.model is not set in settings.yaml")
        provider = settings.providers[model_cfg.provider]
        api_key = secrets.get(provider.api_key_env)
        if not api_key:
            raise LLMConfigError(f"{provider.api_key_env} is not set (see .env.example)")
        retry = settings.llm_client
        return cls(
            base_url=provider.base_url,
            api_key=api_key,
            model=model_cfg.model,
            provider=model_cfg.provider,
            temperature=model_cfg.temperature,
            timeout_s=retry.timeout_s,
            max_retries=retry.max_retries,
            backoff_base_s=retry.backoff_base_s,
            backoff_max_s=retry.backoff_max_s,
            http_client=http_client,
            sleep=sleep,
            pacer=get_pacer(model_cfg.provider) if pace else None,
            call_log=call_log,
        )

    def _backoff_s(self, attempt: int, error: Exception) -> float:
        retry_after = (
            error.response.headers.get("retry-after")
            if isinstance(error, openai.APIStatusError)
            else None
        )
        if retry_after is not None:
            try:
                return min(self.backoff_max_s, max(0.0, float(retry_after)))
            except ValueError:
                pass
        return min(self.backoff_max_s, self.backoff_base_s * 2**attempt)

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
        """Send one chat completion; retry on 429, 5xx and timeouts. Logs model, tokens, latency."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature if temperature is None else temperature,
        }
        tokens_limit = self.max_tokens if max_tokens is None else max_tokens
        if tokens_limit is not None:
            kwargs["max_tokens"] = tokens_limit
        if response_format is not None:
            kwargs["response_format"] = response_format
        if extra_body:
            kwargs["extra_body"] = extra_body  # provider options, e.g. reasoning_effort
        input_estimate = estimate_tokens(
            *(m["content"] for m in messages), json.dumps(response_format or {})
        )

        start = time.perf_counter()
        attempt = 0
        while True:
            reservation = await self.pacer.acquire(input_estimate, stage) if self.pacer else None
            attempt_start = time.perf_counter()
            try:
                raw = await self._client.chat.completions.with_raw_response.create(**kwargs)
                completion = raw.parse()
                break
            except openai.APIError as error:
                if self.pacer and reservation:
                    self.pacer.settle(reservation, None, None)
                daily = self._daily_limit(error)
                reason = None if daily else _retry_reason(error)
                if daily or reason is None or attempt >= self.max_retries:
                    label = "daily limit" if daily else reason or "not retryable"
                    logger.error(
                        "llm_failed",
                        extra={
                            "stage": stage,
                            "model": self.model,
                            "status": "error",
                            "attempt": attempt + 1,
                            "error": f"{type(error).__name__}: {label}",
                        },
                    )
                    self._log_call(
                        stage,
                        start,
                        attempt_start,
                        attempt + 1,
                        status="daily_limit" if daily else "error",
                        error=f"{type(error).__name__}: {label}",
                    )
                    if daily:
                        raise daily from error
                    raise
                delay = self._backoff_s(attempt, error)
                logger.warning(
                    "llm_retry",
                    extra={
                        "stage": stage,
                        "model": self.model,
                        "status": "retry",
                        "attempt": attempt + 1,
                        "error": reason,
                        "latency_ms": round(delay * 1000),
                    },
                )
                await self._sleep(delay)
                attempt += 1

        latency_ms = round((time.perf_counter() - attempt_start) * 1000, 1)
        u = completion.usage
        details = getattr(u, "completion_tokens_details", None) if u else None
        usage = TokenUsage(
            prompt_tokens=u.prompt_tokens if u else 0,
            completion_tokens=u.completion_tokens if u else 0,
            total_tokens=u.total_tokens if u else 0,
            reasoning_tokens=getattr(details, "reasoning_tokens", None),
        )
        if self.pacer and reservation:
            self.pacer.settle(
                reservation, usage.total_tokens, usage.completion_tokens, usage.prompt_tokens
            )
        choice = completion.choices[0] if completion.choices else None
        content = choice.message.content if choice else None
        finish_reason = choice.finish_reason if choice else None
        hit_cap = finish_reason == "length"
        model = completion.model or self.model
        logger.info(
            "llm_call",
            extra={
                "stage": stage,
                "model": model,
                "tokens": {
                    "prompt": usage.prompt_tokens,
                    "completion": usage.completion_tokens,
                    "total": usage.total_tokens,
                },
                "latency_ms": latency_ms,
                "attempt": attempt + 1,
                "status": "ok" if content else "error",
            },
        )
        if hit_cap:
            logger.warning(
                "llm_max_tokens_hit",
                extra={"stage": stage, "model": model, "status": "length", "tokens": tokens_limit},
            )
        self._log_call(
            stage,
            start,
            attempt_start,
            attempt + 1,
            status="ok" if content else "empty",
            model=model,
            usage=usage,
            finish_reason=finish_reason,
            hit_max_tokens=hit_cap,
        )
        self._check_daily_headers(raw.headers)
        if not content:
            raise LLMEmptyResponseError(f"empty response from {self.model}")
        return ChatResult(
            content=content,
            model=model,
            usage=usage,
            latency_ms=latency_ms,
            attempts=attempt + 1,
            finish_reason=finish_reason,
        )

    def _daily_limit(self, error: openai.APIError) -> DailyLimitReached | None:
        """A 429 that names a daily quota: stop now (retrying cannot help until the reset)."""
        if not (isinstance(error, openai.APIStatusError) and error.status_code == 429):
            return None
        if not is_daily_limit_message(str(error.message) + " " + str(error.body)):
            return None
        if self.pacer:
            return self.pacer.mark_exhausted("provider returned a daily-limit 429")
        return DailyLimitReached(self.provider, "provider returned a daily-limit 429")

    def _check_daily_headers(self, headers: Any) -> None:
        """Groq: x-ratelimit-remaining-requests counts requests left today (RPD)."""
        remaining = headers.get("x-ratelimit-remaining-requests") if headers else None
        if self.pacer and remaining is not None and remaining.strip() == "0":
            self.pacer.mark_exhausted("provider reports 0 requests left today")

    def _log_call(
        self,
        stage: str,
        start: float,
        attempt_start: float,
        attempts: int,
        *,
        status: str,
        model: str | None = None,
        usage: TokenUsage | None = None,
        finish_reason: str | None = None,
        hit_max_tokens: bool | None = None,
        error: str | None = None,
    ) -> None:
        if self.call_log is None:
            return
        now = time.perf_counter()
        self.call_log.write(
            provider=self.provider,
            model=model or self.model,
            stage=stage,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            reasoning_tokens=usage.reasoning_tokens if usage else None,
            latency_ms=round((now - attempt_start) * 1000, 1),
            wait_ms=round((attempt_start - start) * 1000, 1),
            attempts=attempts,
            status=status,
            finish_reason=finish_reason,
            hit_max_tokens=hit_max_tokens,
            error=error,
        )

    async def aclose(self) -> None:
        await self._client.close()
