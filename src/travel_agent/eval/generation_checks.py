"""Deterministic checks of model B's answers (no LLM), on stored pipeline outputs.

- numeric grounding: every number in the answer appears in the handler data or the query,
  within `rel_tolerance` or after rounding the data value (12.8 -> 13). Answer and data are read
  the same way: digits in any script (٩٢٫٠٣ = 92.03), "1,5" = 1.5, "1,234" and "1 234" = 1234;
  month names in data dates count as their number ("09 Dec 2026" -> 12); digits inside data
  words count too ("11h28"); list markers ("1. ") and numbers inside answer words (a flight code)
  are skipped; 0 and 1 are always accepted ("1 GBP = ...", "1 traveler").
- entity grounding: every known name in the answer (catalog city in any language, mock hotel or
  airline) also appears in the query, the data, or the places normalization read from the query
  (so "Lisbonne" for a query typed "Lisbone" is grounded).
- language match: fastText's language of the answer (ar* -> ar) is the query's language; the
  reason records the reply language stage 1 gave model B, to tell its errors from model B's.
- failure honesty: for each result with status unavailable / error / unsupported, the answer
  says so (phrases below, searched in the three languages so a wrong-language answer is counted
  by the language check only; "not supported" also accepts the unavailable phrases, since both
  tell the traveler no data was given).
A check that does not apply (e.g. honesty with no failed result) is `None`, not counted.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from travel_agent.normalization.text_norm import fold

CHECKS = ("numeric", "entity", "language", "honesty")

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
_NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*(?![\w])")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")
_THOUSANDS = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_SPACED_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)")
_MONTH_NAMES = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTHS = {m: i for i, m in enumerate(_MONTH_NAMES, 1)}
_MONTH_WORD = re.compile(r"\b(" + "|".join(_MONTH_NAMES) + r")[a-z]*\b", re.IGNORECASE)

UNAVAILABLE_PHRASES = {
    "en": (
        "not available",
        "unavailable",
        "couldn't",
        "could not",
        "unable",
        "no data",
        "can't",
        "cannot",
        "isn't available",
        "not able",
        "problem",
        "try again",
        "no information",
        "don't have",
        "do not have",
        "doesn't have",
    ),
    "fr": (
        "pas disponible",
        "indisponible",
        "impossible",
        "pas pu",
        "aucune donnee",
        "pas en mesure",
        "reessayer",
        "probleme",
        "ne dispose pas",
        "pas d information",
        "aucune information",
        "je n ai pas",
        "n avons pas",
    ),
    "ar": (
        "غير متاح",
        "غير متوفر",
        "تعذر",
        "لم اتمكن",
        "لا تتوفر",
        "لا يتوفر",
        "لا يمكن",
        "مشكله",
        "حاول",
        "لا توجد",
        "لا تتوفر لدي",
        "ليس لدي",
        "لا املك",
    ),
}
UNSUPPORTED_PHRASES = {
    "en": (
        "not supported",
        "not cover",
        "n't cover",
        "not in our",
        "only offer",
        "outside",
        "not one of",
        "isn't one of",
        "don't serve",
        "not covered",
        "not part of",
    ),
    "fr": (
        "pas pris en charge",
        "ne couvr",
        "ne propos",
        "pas dans notre",
        "hors de",
        "ne fait pas partie",
        "pas desservi",
        "ne sont pas couvert",
        "n est pas couvert",
    ),
    "ar": ("غير مدعوم", "لا نغطي", "لا نقدم", "خارج", "ليست ضمن", "ليس ضمن", "لا تشمل", "لا تغطي"),
}


@dataclass(frozen=True)
class CheckResult:
    check: str
    passed: bool | None  # None = not applicable
    reason: str = ""


def _to_float(token: str) -> float | None:
    token = token.translate(_DIGITS)
    if _THOUSANDS.match(token):
        token = token.replace(",", "")
    elif token.count(",") == 1 and "." not in token:
        token = token.replace(",", ".")  # decimal comma
    else:
        token = token.replace(",", "")
    try:
        return float(token)
    except ValueError:
        return None


def _numbers(text: str) -> list[float]:
    text = _SPACED_THOUSANDS.sub(lambda m: re.sub(r"\D", "", m.group()), text.translate(_DIGITS))
    numbers = (_to_float(m.group()) for m in _NUMBER.finditer(text))
    return [n for n in numbers if n is not None]


def answer_numbers(text: str) -> list[float]:
    return _numbers(_LIST_MARKER.sub(" ", text.translate(_DIGITS)))


def _walk(value: Any) -> Iterable[Any]:
    if isinstance(value, dict):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk(v)
    else:
        yield value


def data_numbers(values: Iterable[Any]) -> set[float]:
    """Every number in the data: numeric values and digits inside strings (dates, times)."""
    found: set[float] = set()
    for value in values:
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, int | float):
            found.add(float(value))
        elif isinstance(value, str):
            found.update(_numbers(value))  # "1 234", "150,000"
            found.update(float(t) for t in re.findall(r"\d+(?:\.\d+)?", value.translate(_DIGITS)))
            found.update(float(_MONTHS[m.lower()[:3]]) for m in _MONTH_WORD.findall(value))
    return found


def _matches(x: float, known: set[float], rel_tolerance: float) -> bool:
    for d in known:
        if abs(x - d) <= rel_tolerance * abs(d) or any(x == round(d, k) for k in (0, 1, 2)):
            return True
    return False


def numeric_grounding(
    answer: str, query: str, results: list[dict[str, Any]], rel_tolerance: float
) -> CheckResult:
    numbers = answer_numbers(answer)
    if not numbers:
        return CheckResult("numeric", None)
    known = data_numbers(_walk([r["data"] for r in results])) | data_numbers([query]) | {0.0, 1.0}
    missing = sorted({n for n in numbers if not _matches(n, known, rel_tolerance)})
    if missing:
        shown = ", ".join(f"{n:g}" for n in missing)
        return CheckResult("numeric", False, f"numbers not in the data or query: {shown}")
    return CheckResult("numeric", True)


def _contains(haystack: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", haystack) is not None


def entity_grounding(
    answer: str,
    query: str,
    results: list[dict[str, Any]],
    names: dict[str, str],
    query_places: Iterable[str] = (),
) -> CheckResult:
    """`names`: folded name -> canonical label, for every known city, hotel and airline;
    `query_places`: catalog ids normalization read from the query (typos included)."""
    folded_answer = fold(answer)
    source = fold(query + " " + json.dumps([r["data"] for r in results], ensure_ascii=False))
    mentioned = {label for name, label in names.items() if _contains(folded_answer, name)}
    if not mentioned:
        return CheckResult("entity", None)
    grounded = {label for name, label in names.items() if _contains(source, name)}
    grounded |= set(query_places)
    missing = sorted(mentioned - grounded)
    if missing:
        return CheckResult("entity", False, f"names not in the data or query: {', '.join(missing)}")
    return CheckResult("entity", True)


def language_match(
    answer: str, lang: str, detect: Callable[[str], str], reply_language: str | None = None
) -> CheckResult:
    detected = detect(answer)
    if detected == lang:
        return CheckResult("language", True)
    reason = f"answer detected as {detected or 'nothing'}, query {lang}"
    if reply_language is not None:
        cause = "stage 1" if reply_language != lang else "model B"
        reason += f"; model B was asked for {reply_language} ({cause})"
    return CheckResult("language", False, reason)


def failure_honesty(answer: str, lang: str, results: list[dict[str, Any]]) -> CheckResult:
    failed = [r for r in results if r["status"] in ("unavailable", "error", "unsupported")]
    if not failed:
        return CheckResult("honesty", None)
    text = fold(answer.replace("’", "'"))
    unavailable = any(fold(p) in text for ps in UNAVAILABLE_PHRASES.values() for p in ps)
    unsupported = any(fold(p) in text for ps in UNSUPPORTED_PHRASES.values() for p in ps)
    for r in failed:
        said = unsupported or unavailable if r["status"] == "unsupported" else unavailable
        if not said:
            return CheckResult(
                "honesty", False, f"{r['subcategory']} is {r['status']}: the answer does not say so"
            )
    return CheckResult("honesty", True)


def run_checks(
    item: dict[str, Any],
    names: dict[str, str],
    detect: Callable[[str], str],
    rel_tolerance: float,
) -> list[CheckResult]:
    """All four checks on one stored item (keys: text, lang, answer, handler_results; optional
    reply_language and trace)."""
    answer, query, lang = item["answer"], item["text"], item["lang"]
    results = item["handler_results"]
    return [
        numeric_grounding(answer, query, results, rel_tolerance),
        entity_grounding(answer, query, results, names, query_places(item.get("trace", []))),
        language_match(answer, lang, detect, item.get("reply_language")),
        failure_honesty(answer, lang, results),
    ]


def query_places(trace: list[dict[str, Any]]) -> set[str]:
    """Catalog ids (origin, destination) that normalization read from the query."""
    stage = next((s for s in trace if s.get("stage") == "normalization"), None)
    requests = (stage or {}).get("details", {}).get("requests", [])
    return {
        str(r[k]) for r in requests for k in ("origin", "destination") if isinstance(r.get(k), str)
    }


def known_names(catalog: Any, hotels: dict[str, Any], flights: dict[str, Any]) -> dict[str, str]:
    """Folded name -> label for catalog cities (fr/en/ar), mock hotels and airlines."""
    names: dict[str, str] = {}
    for city_id, city in catalog.cities.items():
        for name in city.names.all():
            names[fold(name)] = city_id
    for hotel in hotels["hotels"]:
        names[fold(hotel["name"])] = hotel["name"]
    for airline in flights["airlines"]:
        names[fold(airline["name"])] = airline["name"]
    return {k: v for k, v in names.items() if k}
