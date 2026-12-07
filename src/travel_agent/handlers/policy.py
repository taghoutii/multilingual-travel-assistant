"""Policy handler: the agency's policy document for the subcategory (data/policies/<name>.md).

Documents are in English; model B answers in the user's language. For `visa_documents`, the
destination (catalog city or country) is added; a place outside the catalog -> `unsupported`.
"""

from __future__ import annotations

from functools import cache
from typing import Any

from travel_agent.core.config import PROJECT_ROOT
from travel_agent.core.schemas import HandlerResult
from travel_agent.handlers.base import HandlerContext, place_data, result, unsupported
from travel_agent.normalization.normalize import NormalizedRequest

POLICIES_DIR = PROJECT_ROOT / "data" / "policies"


@cache
def load_policy(subcategory: str) -> str:
    return (POLICIES_DIR / f"{subcategory}.md").read_text("utf-8")


class PolicyHandler:
    name = "policy"

    async def handle(self, req: NormalizedRequest, ctx: HandlerContext) -> HandlerResult:
        sub = str(req.subcategory)
        source = f"policy:{sub}.md"
        if req.unsupported:
            return unsupported(req, source)
        data: dict[str, Any] = {"document": load_policy(sub), "document_language": "en"}
        if req.destination is not None:
            data["destination"] = place_data(req.destination)
        return result(req, "ok", data, source)
