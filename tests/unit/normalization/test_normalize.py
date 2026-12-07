from __future__ import annotations

from datetime import date
from typing import Any

from travel_agent.core.destinations import load_catalog
from travel_agent.core.schemas import Entities, Request
from travel_agent.normalization.dates import Lang
from travel_agent.normalization.lookups import Lookups, build_cities, get_lookups
from travel_agent.normalization.normalize import (
    NormalizedRequest,
    normalize_query,
    normalize_request,
)

TODAY = date(2026, 12, 1)


def norm(sub: str, lang: Lang = "en", **entities: Any) -> NormalizedRequest:
    request = Request.model_validate({"subcategory": sub, "entities": Entities(**entities)})
    return normalize_request(request, lang, TODAY, get_lookups())


def test_places_dates_and_travelers() -> None:
    out = norm(
        "flight_search",
        origin="Paris",
        destination="lisbone",
        date_start="December 10",
        date_end="December 17",
        travelers=2,
    )
    assert out.origin is not None and out.origin.id == "paris"
    assert out.destination is not None and out.destination.id == "lisbon"  # typo matched
    assert (out.date_start, out.date_end) == (date(2026, 12, 10), date(2026, 12, 17))
    assert out.travelers == 2 and not out.unsupported and not out.unparsed


def test_duration_end_date_in_arabic() -> None:
    out = norm("hotel_search", "ar", destination="دبي", date_start="5 ديسمبر", date_end="ثلاث ليال")
    assert out.destination is not None and out.destination.id == "dubai"
    assert (out.date_start, out.date_end) == (date(2026, 12, 5), date(2026, 12, 8))


def test_place_outside_the_catalog_is_flagged() -> None:
    out = norm("weather", destination="Oslo")
    assert out.destination is None
    assert out.unsupported == {"destination": "Oslo"}
    assert out.has("destination")  # given, but not covered: the handler answers unsupported


def test_country_stays_a_country_only_for_visa() -> None:
    visa = norm("visa_documents", destination="Japon")
    assert visa.destination is not None and visa.destination.kind == "country"
    assert visa.destination.id == "JP"
    # elsewhere a catalog country with several cities becomes a choice (asked to the user)
    weather = norm("weather", destination="Japon")
    assert weather.destination is None and not weather.unsupported
    choice = weather.city_choice["destination"]
    assert (choice.country.id, [c.id for c in choice.cities]) == ("JP", ["tokyo", "osaka"])
    assert not weather.has("destination")
    # a country outside the catalog is unsupported, as before
    assert norm("weather", destination="Norvège").unsupported == {"destination": "Norvège"}


# ---- country fill (model A left the destination empty) --------------------------------------


def fill(
    text: str, sub: str = "weather", lang: Lang = "en", lookups: Lookups | None = None, **ent: Any
) -> NormalizedRequest:
    request = Request.model_validate({"subcategory": sub, "entities": Entities(**ent)})
    return normalize_query([request], lang, TODAY, lookups or get_lookups(), text=text)[0]


def test_fill_tunisia_asks_which_city() -> None:
    out = fill("quel temps fait-il en Tunisie", lang="fr")
    assert out.destination_source == "country_fill"
    choice = out.city_choice["destination"]
    assert (choice.country.id, [c.id for c in choice.cities]) == ("TN", ["tunis", "djerba"])


def test_fill_italy_with_several_cities() -> None:
    out = fill(
        "a hotel in Italy from December 10 to December 12",
        sub="hotel_search",
        date_start="December 10",
        date_end="December 12",
    )
    assert out.destination_source == "country_fill"
    assert [c.id for c in out.city_choice["destination"].cities] == ["rome", "milan"]
    assert out.date_start == date(2026, 12, 10)  # the rest of the request is unchanged


def test_fill_a_country_with_one_catalog_city_uses_it() -> None:
    catalog = load_catalog()
    one_city = catalog.model_copy(
        update={"cities": {k: v for k, v in catalog.cities.items() if k != "djerba"}}
    )
    lookups = Lookups(build_cities(one_city), get_lookups()._cur)
    out = fill("météo en Tunisie", lang="fr", lookups=lookups)
    assert out.destination is not None and out.destination.id == "tunis"
    assert out.from_country == {"destination": "TN"}
    assert out.destination_source == "country_fill" and not out.city_choice


def test_fill_a_country_outside_the_catalog_is_unsupported() -> None:
    out = fill("what's the weather like in Norway", lang="en")
    assert out.unsupported == {"destination": "Norway"}
    assert out.has("destination") and out.destination_source == "country_fill"
    ar = fill("الطقس في السعودية", lang="ar")
    assert ar.unsupported == {"destination": "السعودية"}


def test_no_fill_after_an_origin_word() -> None:
    # the user's example: تونس (Tunis / Tunisia) after من, then a city
    assert fill("من تونس إلى روما", lang="ar").destination_source is None
    for text, lang in [
        ("أريد السفر من المغرب", "ar"),
        ("I am flying from Italy", "en"),
        ("je pars depuis la France", "fr"),
        ("je rentre d'Italie", "fr"),
    ]:
        out = fill(text, lang=lang)  # type: ignore[arg-type]
        assert out.destination_source is None and not out.city_choice, text
        assert out.destination is None and not out.unsupported


def test_no_fill_with_two_countries_or_a_model_destination() -> None:
    two = fill("weather in Italy or Spain")
    assert two.destination_source is None and not two.city_choice
    given = fill("weather in Rome, Italy", destination="Rome")
    assert given.destination_source == "model"
    assert given.destination is not None and given.destination.id == "rome"


def test_no_fill_when_the_request_does_not_need_a_destination() -> None:
    out = fill("convert euros to dollars for Italy", sub="currency_exchange")
    assert out.destination is None and out.destination_source is None


def test_currency_words_are_not_countries() -> None:
    assert get_lookups().find_country_mentions("100 francs in euros") == []
    assert [m.id for m in get_lookups().find_country_mentions("hotel in itlay")] == ["IT"]


def test_currencies_by_field() -> None:
    out = norm("currency_exchange", currency_from="dinars algériens", currency_to="MAD", amount=50)
    assert (out.currency_from, out.currency_to, out.amount) == ("DZD", "MAD", 50)
    iso = norm("currency_exchange", currency_from="xof", currency_to="euros")
    assert (iso.currency_from, iso.currency_to) == ("XOF", "EUR")  # any 3-letter code is kept


def test_unparsed_values_count_as_missing() -> None:
    out = norm(
        "hotel_search",
        destination="Rome",
        date_start="someday maybe",
        date_end="December 5",
        budget_currency="sea shells",
        budget_amount=80,
    )
    assert out.date_start is None
    assert out.unparsed["date_start"] == "someday maybe"
    assert out.unparsed["budget_currency"] == "sea shells"


def test_end_date_before_start_date_is_a_conflict() -> None:
    out = norm("hotel_search", destination="Rome", date_start="December 10", date_end="December 4")
    assert out.dates_conflict is True
    assert (out.date_start, out.date_end) == (None, None)
    assert out.unparsed == {"date_start": "December 10", "date_end": "December 4"}


def test_same_day_check_out_is_a_conflict() -> None:
    out = norm("hotel_search", destination="Rome", date_start="December 10", date_end="December 10")
    assert out.dates_conflict is True and out.date_end is None


def test_same_day_flight_return_is_valid() -> None:
    out = norm(
        "flight_search",
        origin="Paris",
        destination="Rome",
        date_start="December 10",
        date_end="December 10",
    )
    assert not out.dates_conflict and not out.unparsed
    assert (out.date_start, out.date_end) == (date(2026, 12, 10), date(2026, 12, 10))


def test_relative_and_next_year_end_dates_are_not_conflicts() -> None:
    weekday = norm(
        "hotel_search", "fr", destination="Rome", date_start="10 décembre", date_end="dimanche"
    )
    assert not weekday.dates_conflict
    assert (weekday.date_start, weekday.date_end) == (date(2026, 12, 10), date(2026, 12, 13))
    new_year = norm(
        "hotel_search", destination="Rome", date_start="December 28", date_end="January 3"
    )
    assert not new_year.dates_conflict and new_year.date_end == date(2027, 1, 3)


def test_duration_waits_for_its_start_date() -> None:
    out = norm("hotel_search", destination="Rome", date_end="3 nights")
    assert out.end_duration_days == 3 and out.date_end is None
    assert out.has("date_end") and "date_end" not in out.unparsed
    out.date_start = date(2026, 12, 20)
    out.sync_end()
    assert out.date_end == date(2026, 12, 23)
