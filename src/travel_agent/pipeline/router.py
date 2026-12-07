"""Stage 6: subcategory -> handler name, read from configs/taxonomy.yaml (static mapping)."""

from __future__ import annotations

from travel_agent.core.taxonomy import Taxonomy


def route(subcategory: str, taxonomy: Taxonomy) -> str:
    return taxonomy.subcategories[subcategory].handler
