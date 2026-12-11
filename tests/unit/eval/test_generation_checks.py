"""Deterministic checks of model B's answers."""

from __future__ import annotations

from typing import Any

import pytest

from travel_agent.core.destinations import load_catalog
from travel_agent.eval.generation_checks import (
    answer_numbers,
    data_numbers,
    entity_grounding,
    failure_honesty,
    known_names,
    language_match,
    numeric_grounding,
    run_checks,
)

WEATHER = [
    {
        "subcategory": "weather",
        "status": "ok",
        "source": "openweathermap:forecast",
        "missing_slots": [],
        "data": {
            "city": {"name": {"en": "Rome"}},
            "date": "2026-12-09",
            "forecast": {
                "temperature_min_c": 3.5,
                "temperature_max_c": 12.8,
                "max_precipitation_probability_percent": 85,
            },
        },
    }
]
HOTELS = {"hotels": [{"name": "Amber Hotel Paris"}, {"name": "Willow Residence Rome"}]}
FLIGHTS = {"airlines": [{"name": "Demo Air"}, {"name": "Skylark Airways"}]}


@pytest.fixture(scope="module")
def names() -> dict[str, str]:
    return known_names(load_catalog(), HOTELS, FLIGHTS)


def test_numbers_in_any_script_and_format() -> None:
    assert answer_numbers("١٠٠ دولار ≈ ٩٢٫٠٣ يورو") == [100.0, 92.03]
    assert answer_numbers("1,5 kg, 1,234 EUR and 12.80") == [1.5, 1234.0, 12.8]
    assert answer_numbers("1. Demo Air\n2. Skylark") == []  # list markers
    assert answer_numbers("flight DA123 at 10:30") == [10.0, 30.0]  # code inside a word skipped
    assert data_numbers(["2026-12-09", 3.5, True, None, "10:30"]) >= {2026, 12, 9, 3.5, 10, 30}


def test_numeric_grounding() -> None:
    ok = "Tomorrow, 9/12: between 3.5 °C and 13 °C, 85% rain."
    assert numeric_grounding(ok, "weather Rome", WEATHER, 0.01).passed is True
    bad = numeric_grounding("About 20 °C and 85% rain.", "weather Rome", WEATHER, 0.01)
    assert bad.passed is False and "20" in bad.reason
    assert numeric_grounding("2 people", "for 2 people", WEATHER, 0.01).passed is True  # query
    assert numeric_grounding("No numbers here.", "q", WEATHER, 0.01).passed is None


def test_entity_grounding(names: dict[str, str]) -> None:
    assert entity_grounding("Rome will be cloudy.", "q", WEATHER, names).passed is True
    assert entity_grounding("روما", "q", WEATHER, names).passed is True  # Arabic name, same city
    bad = entity_grounding("Try Willow Residence Rome or Paris.", "q", WEATHER, names)
    assert bad.passed is False
    assert "Willow Residence Rome" in bad.reason and "paris" in bad.reason
    assert entity_grounding("Paris", "flights to Paris", [], names).passed is True  # in the query
    assert entity_grounding("Hello.", "q", WEATHER, names).passed is None


def test_language_match() -> None:
    assert language_match("Bonjour", "fr", lambda t: "fr").passed is True
    bad = language_match("Hello", "fr", lambda t: "en")
    assert bad.passed is False and "en" in bad.reason


def _failed(status: str) -> list[dict[str, Any]]:
    return [{"subcategory": "weather", "status": status, "source": "x", "data": {}}]


@pytest.mark.parametrize(
    ("answer", "lang", "status", "expected"),
    [
        ("Sorry, the forecast is not available right now.", "en", "unavailable", True),
        ("Désolé, je n’ai pas pu obtenir la météo.", "fr", "error", True),
        ("عذرًا، تعذر الحصول على حالة الطقس.", "ar", "error", True),
        ("Bangkok is not one of the destinations we cover.", "en", "unsupported", True),
        (
            "Nous ne couvrons pas cette ville, elle est hors de notre catalogue.",
            "fr",
            "unsupported",
            True,
        ),
        ("It will be sunny and 25 °C.", "en", "unavailable", False),
        ("Il fera beau.", "fr", "unsupported", False),
    ],
)
def test_failure_honesty(answer: str, lang: str, status: str, expected: bool) -> None:
    assert failure_honesty(answer, lang, _failed(status)).passed is expected


def test_honesty_not_applicable_without_failure() -> None:
    assert failure_honesty("Sunny.", "en", WEATHER).passed is None


def test_run_checks_returns_the_four_checks(names: dict[str, str]) -> None:
    item = {
        "text": "weather Rome",
        "lang": "en",
        "answer": "Rome: 13 °C.",
        "handler_results": WEATHER,
    }
    results = run_checks(item, names, lambda t: "en", 0.01)
    assert [r.check for r in results] == ["numeric", "entity", "language", "honesty"]
    assert [r.passed for r in results] == [True, True, True, None]


def test_spaced_thousands_and_data_formats() -> None:
    assert answer_numbers("1 275 € et 22 836.93 EGP, 8 802,36 THB") == [1275.0, 22836.93, 8802.36]
    assert answer_numbers("le 3 mai 2027, 1 h 41") == [3.0, 2027.0, 1.0, 41.0]
    assert data_numbers(["up to €150,000 and €2,000"]) >= {150000.0, 2000.0}
    assert data_numbers(["Wed, 09 Dec 2026 00:00:02 +0000"]) >= {9.0, 12.0, 2026.0}


def test_entity_grounded_by_the_normalized_query_place(names: dict[str, str]) -> None:
    answer, query = "Je n'ai pas pu obtenir la météo pour Lisbonne.", "météo à Lisbone"
    assert entity_grounding(answer, query, [], names).passed is False
    assert entity_grounding(answer, query, [], names, {"lisbon"}).passed is True


def test_language_reason_names_the_cause() -> None:
    assert "stage 1" in language_match("Hi", "fr", lambda t: "en", "en").reason
    assert "model B" in language_match("Hi", "fr", lambda t: "en", "fr").reason


@pytest.mark.parametrize(
    "answer",
    [
        "Sorry, our agency does not cover flights to Vienna.",
        "I don't have the weather information for Barcelona right now.",
        "I’m sorry, but the weather is not available right now.",  # English, French query
    ],
)
def test_honesty_phrases_found_in_any_language(answer: str) -> None:
    status = "unsupported" if "cover" in answer else "unavailable"
    assert failure_honesty(answer, "fr", _failed(status)).passed is True
