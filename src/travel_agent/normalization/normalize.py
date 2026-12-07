"""Stage 4: turn the raw entities of each request into checked values.

The Phase 1 building blocks are chained per field (lookup table chosen by entity field):
- origin / destination -> catalog cities (`visa_documents` also accepts catalog countries);
  a place outside the catalog is kept in `unsupported` so the handler returns "unsupported";
- currency_from / currency_to / budget_currency -> ISO 4217 codes (a bare 3-letter code is kept);
- date_start / date_end -> dates, with the reference date = today at runtime. `date_end` may be
  a duration: it is kept as a number of days and the end date is recomputed whenever the start
  date changes (`sync_end`), including after a start date is carried over from an earlier turn.
  An explicit end date earlier than the start date is a conflict: both dates are treated as
  unparsed and the user is asked for them again (`dates_conflict`). A flight may return on its
  departure day; for a hotel, a check-out on the check-in day is also a conflict;
- travelers / amounts are copied.
A date or currency that does not normalize goes to `unparsed` and counts as missing, so the user
is asked for it again. Slot defaults (taxonomy.yaml) are applied later by the dialogue state.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from travel_agent.core.schemas import Entities, Request, Subcategory
from travel_agent.normalization.dates import Lang, parse_date, parse_duration_days
from travel_agent.normalization.lookups import Lookups, PlaceKind

PLACE_FIELDS = ("origin", "destination")
CURRENCY_FIELDS = ("currency_from", "currency_to", "budget_currency")
COUNTRY_OK = frozenset({"visa_documents"})  # subcategories whose destination may be a country
SAME_DAY_END_OK = frozenset({"flight_search"})  # a same-day return is a valid trip
_ISO_CODE = re.compile(r"^[A-Za-z]{3}$")


class Place(BaseModel):
    """A catalog city or country."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["city", "country"]
    id: str  # city id (e.g. "lisbon") or ISO country code (e.g. "PT")
    names: dict[str, str]  # fr / en / ar
    country: str  # ISO country code
    iata: str | None = None
    lat: float | None = None
    lon: float | None = None
    currency: str | None = None

    @property
    def name_en(self) -> str:
        return self.names["en"]


class NormalizedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subcategory: Subcategory
    raw: Entities  # model A output
    origin: Place | None = None
    destination: Place | None = None
    date_start: date | None = None
    date_end: date | None = None
    travelers: int | None = None
    amount: float | None = None
    budget_amount: float | None = None
    budget_currency: str | None = None
    currency_from: str | None = None
    currency_to: str | None = None
    unsupported: dict[str, str] = Field(default_factory=dict)  # field -> raw place not in catalog
    unparsed: dict[str, str] = Field(default_factory=dict)  # field -> raw value not normalized
    carried_over: list[str] = Field(default_factory=list)  # slots filled from the previous turn
    defaults_applied: list[str] = Field(default_factory=list)  # slots set from taxonomy defaults
    end_duration_days: int | None = None  # date_end written as a duration ("3 nights")
    dates_conflict: bool = False  # the end date was before the start date: ask for both

    def value(self, slot: str) -> Any:
        return getattr(self, slot)

    def has(self, slot: str) -> bool:
        """A slot counts as given when it has a value, names a place outside the catalog, or
        (date_end) is a duration waiting for its start date."""
        if slot == "date_end" and self.end_duration_days is not None:
            return True
        return self.value(slot) is not None or slot in self.unsupported

    def sync_end(self) -> None:
        """Recompute a duration end date from the start date; flag an end before the start."""
        if self.end_duration_days is not None:
            self.date_end = (
                self.date_start + timedelta(days=self.end_duration_days)
                if self.date_start
                else None
            )
        elif self.date_start and self.date_end and self.ends_too_early(self.date_end):
            self.mark_dates_conflict()

    def ends_too_early(self, end: date) -> bool:
        """A flight may return on its departure day; a hotel check-out must follow check-in."""
        assert self.date_start is not None
        if str(self.subcategory) in SAME_DAY_END_OK:
            return end < self.date_start
        return end <= self.date_start

    def mark_dates_conflict(self) -> None:
        self.dates_conflict = True
        for name in ("date_start", "date_end"):
            value = self.value(name)
            raw = getattr(self.raw, name)
            if raw or value is not None:
                self.unparsed[name] = raw or value.isoformat()
            setattr(self, name, None)


def to_place(lookups: Lookups, kind: PlaceKind, place_id: str) -> Place:
    if kind == "country":
        country = lookups.countries[place_id]
        return Place(kind="country", id=place_id, names=country["names"], country=place_id)
    city = lookups.cities[place_id]
    return Place(
        kind="city",
        id=place_id,
        names=city["names"],
        country=city["country"],
        iata=city["iata"],
        lat=city["lat"],
        lon=city["lon"],
        currency=city["currency"],
    )


def resolve_place(lookups: Lookups, raw: str, subcategory: str) -> Place | None:
    kinds: tuple[PlaceKind, ...] = ("city", "country") if subcategory in COUNTRY_OK else ("city",)
    match = lookups.resolve_place(raw, kinds)
    return None if match is None else to_place(lookups, match.kind, match.id)


def resolve_currency(lookups: Lookups, raw: str) -> str | None:
    code = lookups.resolve_currency(raw)
    if code is None and _ISO_CODE.match(raw.strip()):
        return raw.strip().upper()  # any ISO code: ExchangeRate-API decides if it exists
    return code


def normalize_request(
    request: Request, lang: Lang, today: date, lookups: Lookups
) -> NormalizedRequest:
    ent = request.entities
    sub = str(request.subcategory)
    out = NormalizedRequest(
        subcategory=request.subcategory,
        raw=ent,
        travelers=ent.travelers,
        amount=ent.amount,
        budget_amount=ent.budget_amount,
    )
    for field in PLACE_FIELDS:
        raw = getattr(ent, field)
        if raw:
            place = resolve_place(lookups, raw, sub)
            if place is None:
                out.unsupported[field] = raw
            else:
                setattr(out, field, place)
    for field in CURRENCY_FIELDS:
        raw = getattr(ent, field)
        if raw:
            code = resolve_currency(lookups, raw)
            if code is None:
                out.unparsed[field] = raw
            else:
                setattr(out, field, code)
    normalize_dates(out, lang, today)
    return out


def _next_year(day: date) -> date | None:
    try:
        return day.replace(year=day.year + 1)
    except ValueError:  # 29 February
        return None


def normalize_dates(out: NormalizedRequest, lang: Lang, today: date) -> None:
    ent = out.raw
    if ent.date_start:
        out.date_start = parse_date(ent.date_start, lang, today)
        if out.date_start is None:
            out.unparsed["date_start"] = ent.date_start
    if ent.date_end:
        days = parse_duration_days(ent.date_end)
        if days is not None:
            out.end_duration_days = days
        else:
            start = out.date_start
            out.date_end = parse_date(ent.date_end, lang, today, base=start or today)
            if out.date_end is None:
                out.unparsed["date_end"] = ent.date_end
            elif start is not None:
                # Read after the start date, "December 4" (start December 10) rolls over to next
                # year; read from today it lands before the start: the user wrote an end date
                # earlier than the start date. Relative ends ("dimanche") do not roll over.
                plain = parse_date(ent.date_end, lang, today)
                if (
                    plain is not None
                    and out.ends_too_early(plain)
                    and out.date_end == _next_year(plain)
                ):
                    out.mark_dates_conflict()
                    return
    out.sync_end()


def normalize_query(
    requests: list[Request], lang: Lang, today: date, lookups: Lookups
) -> list[NormalizedRequest]:
    return [normalize_request(r, lang, today, lookups) for r in requests]
