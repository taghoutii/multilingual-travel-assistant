"""Fixed replies of the pipeline (configs/clarify_templates.yaml): clarification questions,
the contact_human reply, and the fallbacks when model A or model B fails."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from travel_agent.core.config import CONFIG_DIR, read_yaml
from travel_agent.core.taxonomy import Taxonomy, get_taxonomy
from travel_agent.gate.language_id import SUPPORTED, Lang

TEMPLATES_PATH = CONFIG_DIR / "clarify_templates.yaml"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClarifyLang(_Frozen):
    ask: str = Field(min_length=1)
    sep: str
    and_: str = Field(alias="and")
    or_: str = Field(alias="or")
    which_city: str = Field(min_length=1)  # {country} and {cities}
    tasks: dict[str, str]
    slots: dict[str, str]
    slot_overrides: dict[str, dict[str, str]] = Field(default_factory=dict)

    def label(self, subcategory: str, slot: str) -> str:
        return self.slot_overrides.get(subcategory, {}).get(slot) or self.slots[slot]

    def join(self, labels: Sequence[str], last: str | None = None) -> str:
        if len(labels) <= 1:
            return "".join(labels)
        return self.sep.join(labels[:-1]) + (self.and_ if last is None else last) + labels[-1]


class ClarifyTemplates(_Frozen):
    clarify: dict[Lang, ClarifyLang]
    contact_human: dict[Lang, str]
    not_understood: dict[Lang, str]
    service_unavailable: dict[Lang, str]

    @model_validator(mode="after")
    def _all_languages(self) -> ClarifyTemplates:
        for name in ("clarify", "contact_human", "not_understood", "service_unavailable"):
            missing = set(SUPPORTED) - set(getattr(self, name))
            if missing:
                raise ValueError(f"{name}: missing languages {sorted(missing)}")
        return self

    def check_taxonomy(self, taxonomy: Taxonomy) -> None:
        """Every subcategory with required slots needs a task and a label for each slot."""
        for lang, t in self.clarify.items():
            for name, spec in taxonomy.subcategories.items():
                if not spec.required_slots:
                    continue
                if name not in t.tasks:
                    raise ValueError(f"clarify.{lang}.tasks: no entry for {name}")
                for slot in (*spec.required_slots, "date_end"):
                    if slot in spec.slots and slot not in t.slots:
                        raise ValueError(f"clarify.{lang}.slots: no label for {slot}")

    def question(self, lang: Lang, items: Sequence[tuple[str, Sequence[str]]]) -> str:
        """One line per (subcategory, missing slots)."""
        t = self.clarify[lang]
        lines = [
            t.ask.format(task=t.tasks[sub], slots=t.join([t.label(sub, s) for s in slots]))
            for sub, slots in items
        ]
        return "\n".join(lines)

    def which_city(self, lang: Lang, country: str, cities: Sequence[str]) -> str:
        """'Which city in Italy do you mean: Rome or Milan?' (names in the user's language)."""
        t = self.clarify[lang]
        return t.which_city.format(country=country, cities=t.join(cities, last=t.or_))


def load_templates(path: Path = TEMPLATES_PATH) -> ClarifyTemplates:
    templates = ClarifyTemplates.model_validate(read_yaml(path))
    templates.check_taxonomy(get_taxonomy())
    return templates


@lru_cache(maxsize=1)
def get_templates() -> ClarifyTemplates:
    return load_templates()
