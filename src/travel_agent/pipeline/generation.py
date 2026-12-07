"""Stage 8: model B writes one answer from all HandlerResults (prompts/generation.md).

System message = the rules, with the "what I can help with" list taken from the off-topic refusal
template in the user's language (one source for that list). User message = a JSON object with
the user's message, the reply language, today's date and the results. Temperature and model come
from settings `models.generation`; output cap `max_output_tokens.generation`.
"""

from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from typing import Any

from travel_agent.core.config import PROJECT_ROOT, get_settings
from travel_agent.core.llm_client import ChatResult, Message
from travel_agent.core.schemas import HandlerResult
from travel_agent.gate.language_id import Lang
from travel_agent.gate.refusals import RefusalTemplates
from travel_agent.handlers.base import ChatModel

PROMPT_PATH = PROJECT_ROOT / "prompts" / "generation.md"


@lru_cache(maxsize=1)
def _template() -> str:
    return PROMPT_PATH.read_text("utf-8")


def system_prompt(lang: Lang, refusals: RefusalTemplates) -> str:
    capabilities = "; ".join(refusals.off_topic[lang].topics)
    text = _template().replace("{{capabilities}}", capabilities)
    if "{{" in text:
        raise ValueError("unresolved placeholder in the generation prompt")
    return text


def user_payload(
    message: str, lang: Lang, today: date, results: list[HandlerResult]
) -> dict[str, Any]:
    return {
        "user_message": message,
        "reply_language": lang,
        "today": today.isoformat(),
        "results": [r.model_dump(mode="json") for r in results],
    }


def build_messages(
    message: str,
    lang: Lang,
    today: date,
    results: list[HandlerResult],
    refusals: RefusalTemplates,
) -> list[Message]:
    payload = json.dumps(user_payload(message, lang, today, results), ensure_ascii=False)
    return [
        {"role": "system", "content": system_prompt(lang, refusals)},
        {"role": "user", "content": payload},
    ]


async def generate(
    llm: ChatModel,
    message: str,
    lang: Lang,
    today: date,
    results: list[HandlerResult],
    refusals: RefusalTemplates,
) -> ChatResult:
    settings = get_settings()
    effort = settings.models["generation"].reasoning_effort
    return await llm.chat(
        build_messages(message, lang, today, results, refusals),
        max_tokens=settings.max_output_tokens["generation"],
        extra_body={"reasoning_effort": effort} if effort else None,
        stage="generation",
    )
