"""Food / attractions handler: general-knowledge facts from model B (prompts/llm_knowledge.md).

The facts are handler data like any other (Phase 6 checks the answer against them), flagged
"general knowledge, verify locally". A place outside the catalog -> `unsupported`, no call.
"""

from __future__ import annotations

from typing import Any

from travel_agent.core.config import PROJECT_ROOT, get_settings
from travel_agent.core.schemas import HandlerResult
from travel_agent.handlers.base import HandlerContext, HandlerError, place_data, result, unsupported
from travel_agent.normalization.normalize import NormalizedRequest

SOURCE = "llm_knowledge"
PROMPT_PATH = PROJECT_ROOT / "prompts" / "llm_knowledge.md"
NOTE = "general knowledge, verify locally"


def knowledge_prompt(topic: str, destination: str) -> str:
    text = PROMPT_PATH.read_text("utf-8")
    return text.replace("{{topic}}", topic).replace("{{destination}}", destination)


def reasoning_extra() -> dict[str, Any] | None:
    effort = get_settings().models["generation"].reasoning_effort
    return {"reasoning_effort": effort} if effort else None


class KnowledgeHandler:
    name = "llm_knowledge"

    async def handle(self, req: NormalizedRequest, ctx: HandlerContext) -> HandlerResult:
        if req.unsupported:
            return unsupported(req, SOURCE)
        place = req.destination
        if place is None:
            raise HandlerError("food/attractions need a destination")
        if ctx.llm is None:
            raise HandlerError("no LLM client for general-knowledge facts")
        topic = str(req.subcategory)
        country = place.country
        prompt = knowledge_prompt(topic, f"{place.name_en} ({country})")
        reply = await ctx.llm.chat(
            [{"role": "user", "content": prompt}],
            max_tokens=get_settings().max_output_tokens["llm_knowledge"],
            extra_body=reasoning_extra(),
            stage="llm_knowledge",
        )
        facts = reply.content.strip()
        if not facts:
            raise HandlerError("empty knowledge answer")
        data = {"destination": place_data(place), "topic": topic, "facts": facts, "note": NOTE}
        return result(req, "ok", data, f"{SOURCE}:{reply.model}")
