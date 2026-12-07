"""Common handler interface and helpers (stage 7).

Each handler turns one NormalizedRequest into a HandlerResult. Handlers run concurrently
(asyncio.gather). `run_handler` makes sure a handler never crashes the turn: any exception becomes
`status="error"`. HTTP calls go through `get_json`: settings `handlers.timeout_s` per attempt and
`handlers.retries` retries on timeouts, transport errors and 5xx.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

import httpx2

from travel_agent.core.config import Secrets
from travel_agent.core.llm_client import ChatResult, Message
from travel_agent.core.logging_setup import get_logger
from travel_agent.core.schemas import HandlerResult, HandlerStatus
from travel_agent.gate.language_id import Lang
from travel_agent.normalization.normalize import NormalizedRequest, Place

logger = get_logger("handlers")


class ChatModel(Protocol):
    """What the pipeline needs from an LLM client (core.llm_client.LLMClient implements it)."""

    async def chat(
        self,
        messages: Sequence[Message],
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        stage: str = "llm",
    ) -> ChatResult: ...


@dataclass
class HandlerContext:
    lang: Lang
    today: date
    http: httpx2.AsyncClient
    secrets: Secrets
    timeout_s: float = 5.0
    retries: int = 1
    llm: ChatModel | None = None  # model B, for the llm_knowledge handler


class Handler(Protocol):
    name: str

    async def handle(self, req: NormalizedRequest, ctx: HandlerContext) -> HandlerResult: ...


class HandlerError(RuntimeError):
    """A handler could not get its data (reported as status "error")."""


def result(
    req: NormalizedRequest,
    status: HandlerStatus,
    data: dict[str, Any],
    source: str,
    missing: list[str] | None = None,
) -> HandlerResult:
    return HandlerResult(
        subcategory=req.subcategory,
        status=status,
        data=data,
        missing_slots=missing or [],
        source=source,
    )


def place_data(place: Place) -> dict[str, Any]:
    data: dict[str, Any] = {"name": place.names, "country": place.country}
    if place.iata:
        data["iata"] = place.iata
    return data


def unsupported(req: NormalizedRequest, source: str) -> HandlerResult:
    """The request names a place outside the destination catalog."""
    return result(req, "unsupported", {"places_not_covered": dict(req.unsupported)}, source)


async def get_json(
    http: httpx2.AsyncClient,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout_s: float,
    retries: int,
) -> tuple[int, Any]:
    """GET a JSON body. Retries timeouts, transport errors and 5xx; returns (status, body)."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = await http.get(url, params=params, timeout=timeout_s)
        except httpx2.TransportError as error:  # includes timeouts
            last = error
            logger.warning(
                "handler_http_retry", extra={"attempt": attempt + 1, "error": str(error)}
            )
            continue
        if response.status_code >= 500:
            last = HandlerError(f"HTTP {response.status_code}")
            logger.warning("handler_http_retry", extra={"attempt": attempt + 1, "error": str(last)})
            continue
        try:
            return response.status_code, response.json()
        except ValueError as error:
            raise HandlerError(f"HTTP {response.status_code}: invalid JSON") from error
    raise HandlerError(f"failed after {retries + 1} attempts: {last}")


async def run_handler(
    handler: Handler, req: NormalizedRequest, ctx: HandlerContext
) -> HandlerResult:
    """Run one handler; never raise (errors become status "error")."""
    try:
        return await handler.handle(req, ctx)
    except Exception as error:
        logger.error(
            "handler_failed",
            extra={"stage": "handlers", "status": "error", "error": f"{handler.name}: {error}"},
        )
        return result(
            req, "error", {"reason": "the service could not be reached"}, f"handler:{handler.name}"
        )
