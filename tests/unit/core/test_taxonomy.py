from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from travel_agent.core.config import read_yaml
from travel_agent.core.schemas import Subcategory
from travel_agent.core.taxonomy import TAXONOMY_PATH, load_taxonomy


def _write(tmp_path: Path, raw: dict[str, object]) -> Path:
    path = tmp_path / "taxonomy.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_fifteen_subcategories_five_categories() -> None:
    taxonomy = load_taxonomy()
    assert len(taxonomy.subcategories) == 15
    per_category = Counter(spec.category for spec in taxonomy.subcategories.values())
    assert len(per_category) == 5
    assert set(per_category.values()) == {3}


def test_enum_matches_taxonomy() -> None:
    assert [s.value for s in Subcategory] == list(load_taxonomy().subcategories)


def test_flight_search_spec() -> None:
    spec = load_taxonomy().subcategories["flight_search"]
    assert spec.category == "flights"
    assert spec.handler == "flights"
    assert spec.required_slots == ("origin", "destination", "date_start")
    assert spec.defaults == {"travelers": 1}


def test_unknown_slot_rejected(tmp_path: Path) -> None:
    raw = read_yaml(TAXONOMY_PATH)
    raw["subcategories"]["weather"]["required_slots"] = ["city"]
    with pytest.raises(ValueError, match="unknown slots"):
        load_taxonomy(_write(tmp_path, raw))


def test_unknown_category_rejected(tmp_path: Path) -> None:
    raw = read_yaml(TAXONOMY_PATH)
    raw["subcategories"]["weather"]["category"] = "misc"
    with pytest.raises(ValidationError, match="unknown category"):
        load_taxonomy(_write(tmp_path, raw))


def test_unknown_handler_rejected(tmp_path: Path) -> None:
    raw = read_yaml(TAXONOMY_PATH)
    raw["subcategories"]["weather"]["handler"] = "magic"
    with pytest.raises(ValidationError, match="unknown handler"):
        load_taxonomy(_write(tmp_path, raw))


def test_default_must_be_optional_slot(tmp_path: Path) -> None:
    raw = read_yaml(TAXONOMY_PATH)
    raw["subcategories"]["weather"]["defaults"] = {"destination": "Paris"}
    with pytest.raises(ValidationError, match="defaults for non-optional"):
        load_taxonomy(_write(tmp_path, raw))
