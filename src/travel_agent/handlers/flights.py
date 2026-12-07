"""Flights handler: deterministic mock over data/mocks/flights.json (fictional airlines).

Offers are computed from the great-circle distance between the two catalog cities and the
airline parameters, with a random generator seeded by the query (origin, destination, date,
travelers), so the same query always gets the same offers. Trips longer than `max_direct_km` get
one stop through a hub. Prices are illustrative (EUR), for all travelers.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from datetime import date
from functools import lru_cache
from typing import Any

from travel_agent.core.config import PROJECT_ROOT
from travel_agent.core.schemas import HandlerResult
from travel_agent.handlers.base import HandlerContext, HandlerError, place_data, result, unsupported
from travel_agent.normalization.lookups import get_lookups
from travel_agent.normalization.normalize import NormalizedRequest, Place

SOURCE = "mock_flights"
MOCK_PATH = PROJECT_ROOT / "data" / "mocks" / "flights.json"
OFFERS = 3


@lru_cache(maxsize=1)
def load_mock() -> dict[str, Any]:
    with MOCK_PATH.open(encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
    return data


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def _coords(place: Place) -> tuple[float, float]:
    assert place.lat is not None and place.lon is not None
    return place.lat, place.lon


def seeded_rng(*parts: object) -> random.Random:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _minutes(value: float) -> str:
    total = round(value)
    return f"{total // 60}h{total % 60:02d}"


def offers(origin: Place, destination: Place, day: date, travelers: int) -> list[dict[str, Any]]:
    mock = load_mock()
    rng = seeded_rng(origin.id, destination.id, day.isoformat(), travelers)
    km = distance_km(_coords(origin), _coords(destination))
    hubs = [h for h in mock["connection_hubs"] if h not in {origin.id, destination.id}]
    airlines = rng.sample(mock["airlines"], k=min(OFFERS, len(mock["airlines"])))
    times = sorted(rng.sample(mock["departure_times"], k=len(airlines)))
    weekend = mock["weekend_multiplier"] if day.weekday() >= 5 else 1.0
    lookups = get_lookups()
    out = []
    for airline, departure in zip(airlines, times, strict=True):
        flight_km = km
        stop: dict[str, Any] | None = None
        minutes = mock["taxi_and_climb_minutes"]
        if km > mock["max_direct_km"] and hubs:
            hub = rng.choice(hubs)
            hub_city = lookups.cities[hub]
            hub_xy = (hub_city["lat"], hub_city["lon"])
            flight_km = distance_km(_coords(origin), hub_xy) + distance_km(
                hub_xy, _coords(destination)
            )
            layover = rng.choice(mock["connection_minutes"])
            minutes += mock["taxi_and_climb_minutes"] + layover
            stop = {"via": hub_city["names"]["en"], "layover": _minutes(layover)}
        minutes += flight_km / mock["cruise_speed_kmh"] * 60
        jitter = 1 + rng.uniform(-mock["price_jitter"], mock["price_jitter"])
        per_person = airline["base_fare_eur"] + airline["price_per_km_eur"] * flight_km
        per_person = round(per_person * weekend * jitter)
        out.append(
            {
                "airline": airline["name"],
                "flight_number": f"{airline['code']}{rng.randint(100, 989)}",
                "date": day.isoformat(),
                "departure_time": departure,
                "duration": _minutes(minutes),
                "stops": 0 if stop is None else 1,
                **({"connection": stop} if stop else {}),
                "price_per_traveler_eur": per_person,
                "total_price_eur": per_person * travelers,
                "baggage": {
                    "cabin_bag_kg": airline["cabin_bag_kg"],
                    "checked_bags_included": airline["checked_bags_included"],
                    "checked_bag_kg": airline["checked_bag_kg"],
                },
            }
        )
    return sorted(out, key=lambda o: o["total_price_eur"])


class FlightsHandler:
    name = "flights"

    async def handle(self, req: NormalizedRequest, ctx: HandlerContext) -> HandlerResult:
        if req.unsupported:
            return unsupported(req, SOURCE)
        origin, destination, day = req.origin, req.destination, req.date_start
        if origin is None or destination is None or day is None:
            raise HandlerError("flight_search needs origin, destination and date_start")
        travelers = req.travelers or 1
        data: dict[str, Any] = {
            "origin": place_data(origin),
            "destination": place_data(destination),
            "travelers": travelers,
            "currency": "EUR",
            "note": "illustrative prices; an agent confirms availability and the final price",
        }
        if origin.id == destination.id:
            data["reason"] = "origin_and_destination_are_the_same_city"
            return result(req, "error", data, SOURCE)
        data["outbound"] = offers(origin, destination, day, travelers)
        if req.date_end is not None:
            data["return"] = offers(destination, origin, req.date_end, travelers)
        return result(req, "ok", data, SOURCE)
