"""Client-side pacing per provider (requests and tokens per minute and per day).

The client waits until a call fits in the provider's limits instead of relying on 429 errors.
Minute limits use a sliding 60-second window. A call reserves an estimate which is replaced by
the real token count once the call returns: input = mean real input tokens of the last calls of
the same stage (input characters / 3 before the first one returns), plus output = mean real
output tokens of the same stage (a default before the first). Daily counters are seeded from
the API call logs of the day (all runs), so a resumed run knows what was already used. When a
daily limit is reached (local counters, a provider header saying no daily requests remain, or a
429 that names a daily limit) `DailyLimitReached` is raised: the caller stops cleanly and
resumes the next day.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from travel_agent.core.api_log import Usage, api_log_dir, usage_since
from travel_agent.core.config import RateLimits, get_settings
from travel_agent.core.logging_setup import get_logger

logger = get_logger("rate_limit")

WINDOW_S = 60.0
CHARS_PER_TOKEN = 3  # rough and on the safe side for fr/en/ar text and JSON schemas
DEFAULT_OUTPUT_ESTIMATE = 200
RECENT_CALLS = 20  # calls per stage averaged for the estimates
DAILY_LIMIT_PATTERN = re.compile(r"per[ _-]?day|\bRPD\b|\bTPD\b|daily", re.IGNORECASE)

Sleep = Callable[[float], Awaitable[None]]


class DailyLimitReached(RuntimeError):
    """The provider's daily quota is used up: stop the run and resume after `resets_at`."""

    def __init__(self, provider: str, reason: str, resets_at: datetime | None = None) -> None:
        when = f"; resets at {resets_at.isoformat(timespec='minutes')}" if resets_at else ""
        super().__init__(f"{provider}: daily limit reached ({reason}){when}")
        self.provider = provider
        self.reason = reason
        self.resets_at = resets_at


def is_daily_limit_message(text: str) -> bool:
    """True when a 429 error message names a daily quota (Groq RPD/TPD, Gemini ...PerDay...)."""
    return bool(DAILY_LIMIT_PATTERN.search(text))


def estimate_tokens(*texts: str) -> int:
    return sum(len(t) for t in texts) // CHARS_PER_TOKEN + 1


@dataclass
class Reservation:
    at: float
    tokens: int
    stage: str = "llm"


class Pacer:
    def __init__(
        self,
        provider: str,
        limits: RateLimits,
        *,
        used_today: Usage | None = None,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.provider = provider
        self.limits = limits
        self._tz = ZoneInfo(limits.day_timezone)
        self._clock = clock
        self._now = now
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._window: deque[Reservation] = deque()
        self._day = self._today()
        used = used_today or Usage()
        self.day_requests = used.requests
        self.day_tokens = used.tokens
        self._exhausted_day: date | None = None
        self._exhausted_reason = ""
        self._inputs: defaultdict[str, deque[int]] = defaultdict(lambda: deque(maxlen=RECENT_CALLS))
        self._outputs: defaultdict[str, deque[int]] = defaultdict(
            lambda: deque(maxlen=RECENT_CALLS)
        )

    # --- day bookkeeping ---------------------------------------------------------------
    def _today(self) -> date:
        return self._now().astimezone(self._tz).date()

    def next_reset(self) -> datetime:
        midnight = datetime.combine(self._today() + timedelta(days=1), datetime.min.time())
        return midnight.replace(tzinfo=self._tz)

    def _roll_day(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self.day_requests, self.day_tokens = today, 0, 0

    def _daily_stop(self, reason: str) -> DailyLimitReached:
        self._exhausted_day = self._day
        self._exhausted_reason = reason
        return DailyLimitReached(self.provider, reason, self.next_reset())

    def mark_exhausted(self, reason: str) -> DailyLimitReached:
        """Record that the provider refused for the day; returns the exception to raise."""
        self._roll_day()
        return self._daily_stop(reason)

    # --- estimates ----------------------------------------------------------------------
    def expected_input(self, stage: str, fallback: int) -> int:
        """Mean real input tokens of the stage's recent calls; `fallback` before the first."""
        seen = self._inputs.get(stage)
        return round(sum(seen) / len(seen)) if seen else fallback

    def expected_output(self, stage: str) -> int:
        seen = self._outputs.get(stage)
        return round(sum(seen) / len(seen)) if seen else DEFAULT_OUTPUT_ESTIMATE

    # --- pacing -------------------------------------------------------------------------
    def _wait_s(self, tokens: int) -> float:
        now = self._clock()
        while self._window and now - self._window[0].at >= WINDOW_S:
            self._window.popleft()
        wait = 0.0
        rpm, tpm = self.limits.requests_per_minute, self.limits.tokens_per_minute
        if rpm is not None and len(self._window) >= rpm:
            wait = self._window[len(self._window) - rpm].at + WINDOW_S - now
        if tpm is not None:
            excess = sum(r.tokens for r in self._window) + min(tokens, tpm) - tpm
            for r in self._window:
                if excess <= 0:
                    break
                excess -= r.tokens
                wait = max(wait, r.at + WINDOW_S - now)
        return max(0.0, wait)

    async def acquire(self, input_estimate: int, stage: str = "llm") -> Reservation:
        """Wait until one call of the stage fits; reserve it.

        `input_estimate` (characters / 3) is used only until a call of the stage has returned.
        """
        tokens = self.expected_input(stage, input_estimate) + self.expected_output(stage)
        async with self._lock:
            while True:
                self._roll_day()
                if self._exhausted_day == self._day:
                    reset = self.next_reset()
                    raise DailyLimitReached(self.provider, self._exhausted_reason, reset)
                rpd, tpd = self.limits.requests_per_day, self.limits.tokens_per_day
                if rpd is not None and self.day_requests + 1 > rpd:
                    raise self._daily_stop(f"{self.day_requests}/{rpd} requests today")
                if tpd is not None and self.day_tokens + tokens > tpd:
                    raise self._daily_stop(f"{self.day_tokens}+{tokens} > {tpd} tokens today")
                wait = self._wait_s(tokens)
                if wait <= 0:
                    break
                logger.info(
                    "rate_limit_wait",
                    extra={
                        "stage": "pacing",
                        "model": self.provider,
                        "latency_ms": round(wait * 1000),
                    },
                )
                await self._sleep(wait)
            reservation = Reservation(self._clock(), tokens, stage)
            self._window.append(reservation)
            self.day_requests += 1
            self.day_tokens += tokens
            return reservation

    def settle(
        self,
        reservation: Reservation,
        total_tokens: int | None,
        output_tokens: int | None,
        input_tokens: int | None = None,
    ) -> None:
        """Replace the estimate by the real count (None = keep the estimate, e.g. on errors)."""
        if total_tokens is not None:
            self.day_tokens += total_tokens - reservation.tokens
            reservation.tokens = total_tokens
        if input_tokens is not None:
            self._inputs[reservation.stage].append(input_tokens)
        if output_tokens is not None:
            self._outputs[reservation.stage].append(output_tokens)


_PACERS: dict[str, Pacer] = {}


def get_pacer(provider: str) -> Pacer:
    """One shared pacer per provider in this process, seeded with today's logged usage."""
    if provider not in _PACERS:
        limits = get_settings().providers[provider].limits
        tz = ZoneInfo(limits.day_timezone)
        midnight = datetime.combine(datetime.now(tz).date(), datetime.min.time(), tzinfo=tz)
        used = usage_since(api_log_dir(), provider, midnight)
        _PACERS[provider] = Pacer(provider, limits, used_today=used)
    return _PACERS[provider]
