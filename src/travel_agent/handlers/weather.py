"""Weather handler: OpenWeatherMap free tier only, by the catalog city's lat/lon.

- no date, or today -> `/weather` (current conditions);
- a date within the 5-day forecast -> `/forecast` (3-hour steps), summarized for that local day;
- a past date, or a date beyond the forecast range -> `unavailable` with the reason, and no
  call is made. Climate averages are never invented. One Call is never used.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime, timedelta
from typing import Any

from travel_agent.core.config import get_settings
from travel_agent.core.schemas import HandlerResult
from travel_agent.handlers.base import (
    HandlerContext,
    HandlerError,
    get_json,
    place_data,
    result,
    unsupported,
)
from travel_agent.normalization.normalize import NormalizedRequest

SOURCE = "openweathermap"
FORECAST_DAYS = 5  # the free forecast covers today + 5 days (partly)


def _local_day(timestamp: int, offset_s: int) -> date:
    return (datetime.fromtimestamp(timestamp, tz=UTC) + timedelta(seconds=offset_s)).date()


def _kmh(speed_ms: float) -> float:
    return round(speed_ms * 3.6, 1)


def summarize_current(body: dict[str, Any]) -> dict[str, Any]:
    main, wind = body.get("main", {}), body.get("wind", {})
    return {
        "temperature_c": round(main["temp"], 1),
        "feels_like_c": round(main.get("feels_like", main["temp"]), 1),
        "conditions": body["weather"][0]["description"],
        "humidity_percent": main.get("humidity"),
        "wind_kmh": _kmh(wind.get("speed", 0.0)),
    }


def summarize_day(body: dict[str, Any], day: date) -> dict[str, Any] | None:
    offset = int(body.get("city", {}).get("timezone", 0))
    entries = [e for e in body.get("list", []) if _local_day(int(e["dt"]), offset) == day]
    if not entries:
        return None
    conditions = Counter(e["weather"][0]["description"] for e in entries)
    return {
        "temperature_min_c": round(min(e["main"]["temp_min"] for e in entries), 1),
        "temperature_max_c": round(max(e["main"]["temp_max"] for e in entries), 1),
        "conditions": conditions.most_common(1)[0][0],
        "max_precipitation_probability_percent": round(
            100 * max(float(e.get("pop", 0.0)) for e in entries)
        ),
        "max_wind_kmh": _kmh(max(e.get("wind", {}).get("speed", 0.0) for e in entries)),
    }


class WeatherHandler:
    name = "weather"

    async def handle(self, req: NormalizedRequest, ctx: HandlerContext) -> HandlerResult:
        if req.unsupported:
            return unsupported(req, SOURCE)
        place = req.destination
        if place is None or place.lat is None or place.lon is None:
            raise HandlerError("weather needs a catalog city")
        day = req.date_start
        base = {"city": place_data(place)}
        last_day = ctx.today + timedelta(days=FORECAST_DAYS)
        if day is not None and day < ctx.today:
            return result(
                req, "unavailable", {**base, "date": day.isoformat(), "reason": "past_date"}, SOURCE
            )
        if day is not None and day > last_day:
            data = {
                **base,
                "date": day.isoformat(),
                "reason": "beyond_forecast_range",
                "forecast_available_until": last_day.isoformat(),
            }
            return result(req, "unavailable", data, SOURCE)

        service = get_settings().services["openweathermap"]
        key = ctx.secrets.get(service.api_key_env)
        if not key:
            raise HandlerError(f"{service.api_key_env} is not set")
        params = {"lat": place.lat, "lon": place.lon, "units": "metric", "appid": key}
        endpoint = "weather" if day is None or day == ctx.today else "forecast"
        status, body = await get_json(
            ctx.http,
            f"{service.base_url}/{endpoint}",
            params=params,
            timeout_s=ctx.timeout_s,
            retries=ctx.retries,
        )
        if status != 200:
            raise HandlerError(f"openweathermap HTTP {status}")
        if endpoint == "weather":
            data = {**base, "date": ctx.today.isoformat(), "current": summarize_current(body)}
            return result(req, "ok", data, f"{SOURCE}:current")
        assert day is not None
        summary = summarize_day(body, day)
        if summary is None:
            data = {
                **base,
                "date": day.isoformat(),
                "reason": "beyond_forecast_range",
                "forecast_available_until": last_day.isoformat(),
            }
            return result(req, "unavailable", data, f"{SOURCE}:forecast")
        data = {**base, "date": day.isoformat(), "forecast": summary}
        return result(req, "ok", data, f"{SOURCE}:forecast")
