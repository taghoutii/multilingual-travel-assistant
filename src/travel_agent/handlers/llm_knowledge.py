"""Food / attractions handler: general-knowledge facts from model B (prompts/llm_knowledge.md).

The facts are handler data like any other (the generation eval checks the answer against
them), flagged "general knowledge, verify locally". A place outside the catalog ->
`unsupported`, no call.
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


TOPIC_LINE = '- for "'  # prompt lines with per-topic instructions: - for "<topic>": ...


def knowledge_prompt(topic: str, destination: str) -> str:
    """The prompt for one topic: only that topic's instruction line is kept, so the facts are
    not mixed with the other topic (food facts listing sights)."""
    text = PROMPT_PATH.read_text("utf-8")
    own = f'{TOPIC_LINE}{topic}":'
    lines = text.splitlines(keepends=True)
    kept = [ln for ln in lines if not ln.startswith(TOPIC_LINE) or ln.startswith(own)]
    if sum(ln.startswith(own) for ln in kept) != 1:
        raise ValueError(f"{PROMPT_PATH.name}: no instruction line for topic {topic!r}")
    return "".join(kept).replace("{{topic}}", topic).replace("{{destination}}", destination)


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
