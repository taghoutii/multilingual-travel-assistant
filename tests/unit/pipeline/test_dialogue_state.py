from __future__ import annotations

from datetime import date
from typing import Any

from travel_agent.core.schemas import Entities, Request
from travel_agent.core.taxonomy import get_taxonomy
from travel_agent.normalization.lookups import get_lookups
from travel_agent.normalization.normalize import NormalizedRequest, normalize_request
from travel_agent.pipeline import dialogue_state as ds
from travel_agent.pipeline.context import Pending, SessionState

TODAY = date(2026, 12, 1)
TAX = get_taxonomy()


def norm(sub: str, **entities: Any) -> NormalizedRequest:
    request = Request.model_validate({"subcategory": sub, "entities": Entities(**entities)})
    return normalize_request(request, "en", TODAY, get_lookups())


def remembered(*requests: NormalizedRequest) -> SessionState:
    state = SessionState()
    ds.update_state(state, list(requests), None)
    return state


def test_carry_over_fills_only_missing_required_slots() -> None:
    state = remembered(
        norm(
            "flight_search",
            origin="Paris",
            destination="Rome",
            date_start="December 10",
            date_end="December 14",
        )
    )
    hotel = norm("hotel_search")
    ds.carry_over(hotel, state, TAX)
    assert hotel.destination is not None and hotel.destination.id == "rome"
    assert (hotel.date_start, hotel.date_end) == (date(2026, 12, 10), date(2026, 12, 14))
    assert hotel.carried_over == ["destination", "date_start", "date_end"]
    weather = norm("weather", destination="Tunis")
    ds.carry_over(weather, state, TAX)
    assert weather.destination is not None and weather.destination.id == "tunis"
    assert weather.date_start is None  # optional slots are never carried


def test_country_is_not_carried_into_a_city_slot() -> None:
    state = remembered(norm("visa_documents", destination="Japon"))
    weather = norm("weather")
    ds.carry_over(weather, state, TAX)
    assert weather.destination is None and ds.missing_slots(weather, TAX) == ["destination"]


def test_unsupported_place_is_carried_as_unsupported() -> None:
    state = remembered(norm("weather", destination="Oslo"))
    food = norm("food")
    ds.carry_over(food, state, TAX)
    assert food.unsupported == {"destination": "Oslo"} and ds.missing_slots(food, TAX) == []


def test_defaults_are_applied_and_not_remembered() -> None:
    flight = norm("flight_search", origin="Paris", destination="Rome", date_start="December 10")
    ds.apply_defaults(flight, TAX)
    assert flight.travelers == 1 and flight.defaults_applied == ["travelers"]
    assert "travelers" not in remembered(flight).slots


def test_unparsed_required_slot_is_missing_and_not_carried() -> None:
    state = remembered(
        norm("hotel_search", destination="Rome", date_start="December 3", date_end="December 5")
    )
    hotel = norm("hotel_search", destination="Nice", date_start="whenever", date_end="Dec 9")
    ds.carry_over(hotel, state, TAX)
    assert hotel.date_start is None
    assert ds.missing_slots(hotel, TAX) == ["date_start"]


def test_pending_clarification_lasts_two_turns() -> None:
    first = ds.next_pending(None, "flight to Rome")
    assert first == Pending(text="flight to Rome", turns=1)
    second = ds.next_pending(first, "flight to Rome\ntomorrow")
    assert second is not None and second.turns == 2
    assert ds.next_pending(second, "...") is None


def test_store_isolates_sessions_and_copies_state() -> None:
    store = ds.SessionStore()
    state = store.load("a")
    state.lang = "fr"
    assert store.load("a").lang is None  # not saved yet
    store.save("a", state)
    assert store.load("a").lang == "fr" and store.load("b").lang is None
    store.reset("a")
    assert store.load("a").lang is None


def test_duration_end_is_recomputed_after_the_start_is_carried_over() -> None:
    state = remembered(
        norm("flight_search", origin="Paris", destination="Rome", date_start="December 10")
    )
    hotel = norm("hotel_search", date_end="3 nights")
    ds.carry_over(hotel, state, TAX)
    assert hotel.carried_over == ["destination", "date_start"]  # the duration is kept
    assert (hotel.date_start, hotel.date_end) == (date(2026, 12, 10), date(2026, 12, 13))
    assert ds.missing_slots(hotel, TAX) == []


def test_duration_without_any_start_asks_only_for_the_start() -> None:
    hotel = norm("hotel_search", destination="Rome", date_end="une semaine")
    ds.carry_over(hotel, SessionState(), TAX)
    assert ds.missing_slots(hotel, TAX) == ["date_start"]


def test_new_duration_replaces_a_remembered_end_date() -> None:
    state = remembered(
        norm("hotel_search", destination="Rome", date_start="December 3", date_end="December 5")
    )
    hotel = norm("hotel_search", date_end="4 nights")
    ds.carry_over(hotel, state, TAX)
    assert (hotel.date_start, hotel.date_end) == (date(2026, 12, 3), date(2026, 12, 7))
    assert "date_end" not in hotel.carried_over


def test_explicit_end_before_a_carried_start_asks_for_both_dates() -> None:
    state = remembered(
        norm("flight_search", origin="Paris", destination="Rome", date_start="December 20")
    )
    hotel = norm("hotel_search", date_end="December 15")
    ds.carry_over(hotel, state, TAX)
    assert hotel.dates_conflict
    assert ds.missing_slots(hotel, TAX) == ["date_start", "date_end"]


def test_same_day_return_after_a_carried_departure_is_valid() -> None:
    state = remembered(norm("weather", destination="Rome", date_start="December 20"))
    flight = norm("flight_search", origin="Paris", destination="Rome", date_end="December 20")
    ds.carry_over(flight, state, TAX)
    assert not flight.dates_conflict
    assert (flight.date_start, flight.date_end) == (date(2026, 12, 20), date(2026, 12, 20))
    assert ds.missing_slots(flight, TAX) == []


def test_dates_conflict_asks_for_both_dates_even_when_the_end_is_optional() -> None:
    flight = norm(
        "flight_search",
        origin="Paris",
        destination="Rome",
        date_start="December 10",
        date_end="December 4",
    )
    ds.carry_over(flight, SessionState(), TAX)
    assert ds.missing_slots(flight, TAX) == ["date_start", "date_end"]


def test_a_country_named_now_is_asked_not_replaced_by_a_remembered_city() -> None:
    state = remembered(norm("weather", destination="Rome"))
    weather = norm("weather", destination="Japan")  # several catalog cities: a choice
    ds.carry_over(weather, state, TAX)
    assert weather.destination is None and "destination" not in weather.carried_over
    assert ds.missing_slots(weather, TAX) == ["destination"]
    slots, _ = ds.remembered_slots([weather])
    assert "city_choice" not in slots and "destination" not in slots
