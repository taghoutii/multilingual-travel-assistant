"""Production wrapper: retry once with the validation error, then fall back to the API parser.

Rule (production only; benchmark runs call each contender's `predict` directly, with no retry
and no fallback):
1. primary.predict(text) -> valid: done;
2. invalid -> retry `retries` times with the validation error appended to the user message;
3. still invalid -> fallback.predict(text) (gpt-oss-120b); still invalid -> InvalidOutputError.
Every retry and fallback is logged with its reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from travel_agent.core.logging_setup import get_logger
from travel_agent.core.schemas import ParsedQuery
from travel_agent.understanding.base import Prediction, Understander
from travel_agent.understanding.prompt import InvalidOutputError, retry_note

logger = get_logger("understanding")

Path = Literal["primary", "retry", "fallback"]


@dataclass(frozen=True)
class RobustResult:
    parsed: ParsedQuery
    path: Path
    attempts: list[Prediction] = field(default_factory=list)


class RobustUnderstander(Understander):
    name = "robust"

    def __init__(
        self, primary: Understander, fallback: Understander | None, retries: int = 1
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.retries = retries

    async def predict(self, text: str, feedback: str | None = None) -> Prediction:
        result = await self.parse_with_trace(text)
        return result.attempts[-1]

    async def parse(self, text: str) -> ParsedQuery:
        return (await self.parse_with_trace(text)).parsed

    async def parse_with_trace(self, text: str) -> RobustResult:
        attempts = [await self.primary.predict(text)]
        if attempts[-1].parsed is not None:
            return RobustResult(attempts[-1].parsed, "primary", attempts)

        for n in range(1, self.retries + 1):
            reason = attempts[-1].error or "invalid output"
            logger.warning(
                "understanding_retry",
                extra={
                    "stage": "understanding",
                    "model": self.primary.name,
                    "status": "retry",
                    "attempt": n,
                    "error": reason,
                },
            )
            feedback = retry_note(attempts[-1].raw, reason)
            attempts.append(await self.primary.predict(text, feedback=feedback))
            if attempts[-1].parsed is not None:
                return RobustResult(attempts[-1].parsed, "retry", attempts)

        reason = attempts[-1].error or "invalid output"
        if self.fallback is None:
            raise InvalidOutputError(f"{self.primary.name}: {reason}")
        logger.warning(
            "understanding_fallback",
            extra={
                "stage": "understanding",
                "model": self.fallback.name,
                "status": "fallback",
                "attempt": len(attempts) + 1,
                "error": f"{self.primary.name} invalid after {self.retries} retry: {reason}",
            },
        )
        attempts.append(await self.fallback.predict(text))
        final = attempts[-1]
        if final.parsed is None:
            logger.error(
                "understanding_failed",
                extra={
                    "stage": "understanding",
                    "model": self.fallback.name,
                    "status": "error",
                    "error": final.error,
                },
            )
            raise InvalidOutputError(f"{self.fallback.name}: {final.error}")
        return RobustResult(final.parsed, "fallback", attempts)
