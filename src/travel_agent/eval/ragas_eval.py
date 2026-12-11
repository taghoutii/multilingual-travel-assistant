"""RAGAS faithfulness and answer relevancy of model B's stored answers. Needs the `eval` group.

- Judge: the `ragas_judge` model in settings.yaml (Gemini, a different family than model B)
  through the project's `LLMClient`, so every call is paced, retried and written to the API call
  log, and a daily limit stops the run cleanly. JSON mode; the answer is validated against the
  metric's Pydantic model, with one retry carrying the validation error. Temperature 0 and the
  lowest reasoning setting: `models.ragas_judge.reasoning_effort` (minimal); if the endpoint
  refuses it, `low` is used for the rest of the run (recorded in the run's meta).
- Embeddings (answer relevancy): the local MiniLM (`embeddings_model`), no embedding API.
- Context for faithfulness (`contexts_for`): the user's message (answers restate its place and
  dates), the handler results the answer was written from, as JSON, and the "what I can help
  with" topic list that model B's instructions give it (in the reply language), since refusals
  and "not supported" answers repeat that list.
ragas is imported inside the functions, so the module loads without the `eval` group.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import openai
from pydantic import BaseModel, ValidationError

from travel_agent.core.config import get_settings
from travel_agent.core.embeddings import Embedder
from travel_agent.core.llm_client import LLMClient

FALLBACK_EFFORT = "low"
SCHEMA_INSTRUCTION = (
    "\n\nAnswer with one JSON object only (no prose, no code fence) that validates against "
    "this JSON Schema:\n{schema}"
)


METRICS = ("faithfulness", "answer_relevancy")
CONTEXT_NAME = "query+results+topics"
QUERY_CONTEXT = "The user's message: {query}"
TOPICS_CONTEXT = "What the assistant can help with (from its instructions): {topics}."


class JudgeOutputError(RuntimeError):
    """The judge's answer did not validate, even after the retry."""


def context_for(results: list[dict[str, Any]]) -> str:
    """The facts the answer may use: subcategory, status, missing slots and data of each result."""
    rows = [
        {k: r[k] for k in ("subcategory", "status", "missing_slots", "data") if k in r}
        for r in results
    ]
    return json.dumps(rows, ensure_ascii=False, indent=1)


def contexts_for(query: str, results: list[dict[str, Any]], topics: Sequence[str]) -> list[str]:
    """Faithfulness contexts: the user's message, the handler results, the topic list."""
    return [
        QUERY_CONTEXT.format(query=query),
        context_for(results),
        TOPICS_CONTEXT.format(topics="; ".join(topics)),
    ]


class Judge:
    """Structured generation on the judge model: prompt -> validated Pydantic object."""

    def __init__(self, client: Any, max_tokens: int, effort: str | None) -> None:
        self.client = client
        self.max_tokens = max_tokens
        self.effort = effort
        self.effort_fallback_used = False

    @classmethod
    def from_settings(cls, call_log: Any = None) -> Judge:
        settings = get_settings()
        client = LLMClient.from_settings("ragas_judge", call_log=call_log)
        return cls(
            client,
            settings.max_output_tokens["ragas_judge"],
            settings.models["ragas_judge"].reasoning_effort,
        )

    async def _chat(self, messages: list[dict[str, str]]) -> str:
        while True:
            extra = {"reasoning_effort": self.effort} if self.effort else None
            try:
                reply = await self.client.chat(
                    messages,
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    max_tokens=self.max_tokens,
                    extra_body=extra,
                    stage="ragas_judge",
                )
                return str(reply.content)
            except openai.BadRequestError as error:
                refused = "reasoning" in str(error).lower() and self.effort != FALLBACK_EFFORT
                if not refused:
                    raise
                self.effort, self.effort_fallback_used = FALLBACK_EFFORT, True

    async def generate(self, prompt: str, response_model: type[BaseModel]) -> BaseModel:
        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        messages = [{"role": "user", "content": prompt + SCHEMA_INSTRUCTION.format(schema=schema)}]
        content = await self._chat(messages)
        try:
            return response_model.model_validate_json(_strip_fence(content))
        except ValidationError as error:
            messages += [
                {"role": "assistant", "content": content},
                {"role": "user", "content": f"Invalid: {error}. Answer again with valid JSON."},
            ]
            content = await self._chat(messages)
            try:
                return response_model.model_validate_json(_strip_fence(content))
            except ValidationError as again:
                raise JudgeOutputError(str(again)) from again


def _strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


def ragas_adapters(judge: Judge, embed: Embedder) -> tuple[Any, Any]:
    """The judge and the embedder wrapped in ragas' base classes (imports ragas)."""
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms.base import InstructorBaseRagasLLM

    class JudgeLLM(InstructorBaseRagasLLM):
        def generate(self, prompt: str, response_model: Any) -> Any:
            raise NotImplementedError("async only (agenerate)")

        async def agenerate(self, prompt: str, response_model: Any) -> Any:
            return await judge.generate(prompt, response_model)

    class LocalEmbeddings(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            return [float(v) for v in embed([text])[0]]

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return self.embed_text(text)

    return JudgeLLM(), LocalEmbeddings()


class RagasScorer:
    def __init__(
        self, judge: Judge, embed: Embedder, strictness: int, topics: Mapping[str, Sequence[str]]
    ) -> None:
        """`topics`: reply language -> the topic list model B's instructions gave it."""
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness

        llm, embeddings = ragas_adapters(judge, embed)
        self.judge = judge
        self.topics = topics
        self.faithfulness = Faithfulness(llm=llm)
        self.relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=strictness)

    async def score(self, item: dict[str, Any], metrics: Sequence[str] = METRICS) -> dict[str, Any]:
        """The asked metrics; a metric whose judge output failed is null + error."""
        out: dict[str, Any] = {"id": item["id"]}
        errors = []
        lang = item.get("reply_language") or item["lang"]
        contexts = contexts_for(item["text"], item["handler_results"], self.topics[lang])
        calls = {
            "faithfulness": lambda: self.faithfulness.ascore(
                item["text"], item["answer"], contexts
            ),
            "answer_relevancy": lambda: self.relevancy.ascore(item["text"], item["answer"]),
        }
        for name in metrics:
            call = calls[name]
            try:
                value = float((await call()).value)
                out[name] = None if math.isnan(value) else value
            except JudgeOutputError as error:
                out[name] = None
                errors.append(f"{name}: {error}"[:300])
        out["error"] = "; ".join(errors) or None
        return out
