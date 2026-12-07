"""Hotels handler: deterministic mock over data/mocks/hotels.json (fictional hotels, 3 per city).

Rooms = ceil(travelers / 2). The budget is compared per night, for all rooms (`budget_basis:
per_night` in the data so the answer states it). A budget in another currency is converted to
EUR with the currency service; if the conversion fails, the budget is not applied and the data
says so. When no hotel fits the budget, the cheapest one is given as the closest option.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any

from travel_agent.core.config import PROJECT_ROOT
from travel_agent.core.schemas import HandlerResult
from travel_agent.handlers.base import HandlerContext, HandlerError, place_data, result, unsupported
from travel_agent.handlers.currency import convert
from travel_agent.normalization.normalize import NormalizedRequest

SOURCE = "mock_hotels"
MOCK_PATH = PROJECT_ROOT / "data" / "mocks" / "hotels.json"
TRAVELERS_PER_ROOM = 2


@lru_cache(maxsize=1)
def load_hotels() -> list[dict[str, Any]]:
    with MOCK_PATH.open(encoding="utf-8") as f:
        hotels: list[dict[str, Any]] = json.load(f)["hotels"]
    return hotels


def offer(hotel: dict[str, Any], nights: int, rooms: int) -> dict[str, Any]:
    per_night = hotel["price_per_night_eur"] * rooms
    return {
        "name": hotel["name"],
        "stars": hotel["stars"],
        "rating": hotel["rating"],
        "distance_center_km": hotel["distance_center_km"],
        "breakfast_included": hotel["breakfast_included"],
        "amenities": hotel["amenities"],
        "free_cancellation_until_days_before": hotel["free_cancellation_days"],
        "price_per_room_per_night_eur": hotel["price_per_night_eur"],
        "price_per_night_eur": per_night,
        "total_price_eur": per_night * nights,
    }


async def budget_in_eur(
    req: NormalizedRequest, ctx: HandlerContext
) -> tuple[float | None, dict[str, Any]]:
    """Budget per night in EUR (None = not applied) and what the answer should know about it."""
    if req.budget_amount is None:
        return None, {}
    currency = req.budget_currency or "EUR"
    info: dict[str, Any] = {
        "budget": {"amount": req.budget_amount, "currency": currency},
        "budget_basis": "per_night",
    }
    if req.budget_currency is None:
        info["budget_currency_assumed"] = True
    if currency == "EUR":
        return req.budget_amount, info
    try:
        converted = await convert(ctx, currency, "EUR", req.budget_amount)
    except Exception:
        info["budget_not_applied"] = "the currency conversion is unavailable"
        return None, info
    info["budget"]["in_eur"] = converted["converted_amount"]
    return float(converted["converted_amount"]), info


class HotelsHandler:
    name = "hotels"

    async def handle(self, req: NormalizedRequest, ctx: HandlerContext) -> HandlerResult:
        if req.unsupported:
            return unsupported(req, SOURCE)
        city, start, end = req.destination, req.date_start, req.date_end
        if city is None or start is None or end is None:
            raise HandlerError("hotel_search needs destination, date_start and date_end")
        nights = (end - start).days
        travelers = req.travelers or 1
        rooms = math.ceil(travelers / TRAVELERS_PER_ROOM)
        limit, budget_info = await budget_in_eur(req, ctx)
        candidates = [offer(h, nights, rooms) for h in load_hotels() if h["city"] == city.id]
        data: dict[str, Any] = {
            "city": place_data(city),
            "check_in": start.isoformat(),
            "check_out": end.isoformat(),
            "nights": nights,
            "travelers": travelers,
            "rooms": rooms,
            "currency": "EUR",
            "note": "illustrative prices; an agent confirms availability and the final price",
            **budget_info,
        }
        if limit is not None:
            fitting = [c for c in candidates if c["price_per_night_eur"] <= limit]
            if not fitting and candidates:
                data["no_hotel_within_budget"] = True
                data["closest_option"] = min(candidates, key=lambda c: c["price_per_night_eur"])
            candidates = fitting
        data["hotels"] = sorted(candidates, key=lambda c: (-c["rating"], c["total_price_eur"]))
        return result(req, "ok", data, SOURCE)
