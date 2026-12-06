"""Client-side pacing: minute windows, daily stops, estimates replaced by real counts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from travel_agent.core.api_log import Usage
from travel_agent.core.config import RateLimits
from travel_agent.core.rate_limit import (
    DailyLimitReached,
    Pacer,
    estimate_tokens,
    is_daily_limit_message,
)


class FakeTime:
    """Monotonic clock and wall clock advanced only by the pacer's sleeps."""

    def __init__(self) -> None:
        self.t = 0.0
        self.wall = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    def now(self) -> datetime:
        return self.wall

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds
        self.wall += timedelta(seconds=seconds)


def pacer(ft: FakeTime, used: Usage | None = None, **limits: int | str | None) -> Pacer:
    return Pacer(
        "groq",
        RateLimits.model_validate(limits),
        used_today=used,
        clock=ft.clock,
        now=ft.now,
        sleep=ft.sleep,
    )


async def test_requests_per_minute_waits_for_the_window() -> None:
    ft = FakeTime()
    p = pacer(ft, requests_per_minute=2)
    for _ in range(3):
        await p.acquire(10)
    assert ft.sleeps == [60.0]  # the third call waits until the first leaves the window


async def test_tokens_per_minute_uses_real_counts() -> None:
    ft = FakeTime()
    p = pacer(ft, tokens_per_minute=1000)
    first = await p.acquire(300)  # estimate 300 + 200 expected output
    p.settle(first, 900, 100)  # the real call used 900 tokens
    ft.t = 10.0
    await p.acquire(300)  # 900 + 300 + 100 (mean output seen) > 1000: wait for the first to expire
    assert ft.sleeps == [50.0]


async def test_estimate_larger_than_the_minute_limit_does_not_block_forever() -> None:
    ft = FakeTime()
    p = pacer(ft, tokens_per_minute=100)
    await p.acquire(5000)
    await p.acquire(5000)
    assert ft.sleeps == [60.0]


async def test_daily_request_limit_stops_with_reset_time() -> None:
    ft = FakeTime()
    p = pacer(ft, used=Usage(requests=999, tokens=0), requests_per_day=1000)
    await p.acquire(10)
    with pytest.raises(DailyLimitReached) as info:
        await p.acquire(10)
    assert info.value.resets_at == datetime(2026, 12, 5, tzinfo=UTC)
    assert ft.sleeps == []  # never waits for a daily limit


async def test_daily_token_limit_counts_logged_usage() -> None:
    ft = FakeTime()
    p = pacer(ft, used=Usage(requests=10, tokens=199_000), tokens_per_day=200_000)
    with pytest.raises(DailyLimitReached, match="tokens today"):
        await p.acquire(900)


async def test_exhausted_provider_refuses_until_the_next_day() -> None:
    ft = FakeTime()
    p = pacer(ft, day_timezone="America/Los_Angeles")
    p.mark_exhausted("provider returned a daily-limit 429")
    with pytest.raises(DailyLimitReached):
        await p.acquire(10)
    ft.wall += timedelta(days=1)
    await p.acquire(10)  # a new day in the provider's time zone
    assert p.day_requests == 1


def test_reset_is_midnight_in_the_provider_time_zone() -> None:
    ft = FakeTime()  # 10:00 UTC = 02:00 in Los Angeles
    p = pacer(ft, day_timezone="America/Los_Angeles")
    assert p.next_reset().isoformat() == "2026-12-05T00:00:00-08:00"


@pytest.mark.parametrize(
    ("message", "daily"),
    [
        ("Rate limit reached for model on requests per day (RPD): Limit 1000", True),
        ("Rate limit reached ... on tokens per day (TPD): Limit 200000, Used 199990", True),
        ("Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel-FreeTier", True),
        ("Rate limit reached ... on tokens per minute (TPM): Limit 8000", False),
        ("slow down", False),
    ],
)
def test_daily_limit_messages(message: str, daily: bool) -> None:
    assert is_daily_limit_message(message) is daily


def test_estimate_tokens() -> None:
    assert estimate_tokens("a" * 300, "b" * 30) == 111


async def test_input_estimate_uses_real_inputs_of_the_same_stage() -> None:
    ft = FakeTime()
    p = pacer(ft)
    first = await p.acquire(3600, "understanding")  # no call returned yet: characters / 3
    assert first.tokens == 3600 + 200
    p.settle(first, 2400, 70, 2330)
    second = await p.acquire(3600, "understanding")
    assert second.tokens == 2330 + 70  # real input and output of the stage
    other = await p.acquire(500, "generation")
    assert other.tokens == 500 + 200  # another stage keeps its own estimates
