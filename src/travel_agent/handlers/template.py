"""Template handler (contact_human): the agency contact reply in the user's language."""

from __future__ import annotations

from travel_agent.core.schemas import HandlerResult
from travel_agent.handlers.base import HandlerContext, result
from travel_agent.normalization.normalize import NormalizedRequest
from travel_agent.pipeline.templates import get_templates

SOURCE = "template:contact_human"


class TemplateHandler:
    name = "template"

    async def handle(self, req: NormalizedRequest, ctx: HandlerContext) -> HandlerResult:
        reply = get_templates().contact_human[ctx.lang]
        return result(req, "ok", {"reply": reply}, SOURCE)
