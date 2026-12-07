"""A short view of a turn's trace for the UI panel: stages (with a status chip), language, gate
score, intents, handler statuses and latency (the full trace stays available as JSON)."""

from __future__ import annotations

from typing import Any, Literal

from travel_agent.pipeline.context import StageTrace

Chip = Literal["ok", "clarification", "refusal", "error"]


def chip(entry: StageTrace) -> Chip:
    """The UI colour of a stage: ok (green), clarification (amber), refusal or error (red).

    A stop at dialogue_state is a clarification question; a stop whose details carry an error
    (e.g. the polite "service unavailable" reply) is an error; any other stop is a refusal
    (off-topic, not understood)."""
    if entry.status == "error" or "error" in entry.details:
        return "error"
    if entry.status == "stop":
        return "clarification" if entry.stage == "dialogue_state" else "refusal"
    return "ok"


def summarize(trace: list[StageTrace]) -> dict[str, Any]:
    by_stage = {entry.stage: entry.details for entry in trace}
    out: dict[str, Any] = {
        "total_latency_ms": round(sum(entry.latency_ms for entry in trace), 1),
        "stages": [
            {"stage": e.stage, "status": e.status, "latency_ms": e.latency_ms, "chip": chip(e)}
            for e in trace
        ],
    }
    if (lang := by_stage.get("language_id")) is not None:
        out["language"] = {
            k: lang[k] for k in ("lang", "supported", "detected", "confidence") if k in lang
        }
    if (gate := by_stage.get("scope_gate")) is not None:
        out["scope_gate"] = {k: gate[k] for k in ("in_scope", "score", "threshold") if k in gate}
    if (und := by_stage.get("understanding")) is not None:
        requests = (und.get("parsed") or {}).get("requests", [])
        out["intents"] = [r["subcategory"] for r in requests]
        out["understanding_path"] = und.get("path")
        if "model_latency_ms" in und:
            out["understanding_model_latency_ms"] = und["model_latency_ms"]
    if (state := by_stage.get("dialogue_state")) is not None and state.get("missing_slots"):
        out["missing_slots"] = state["missing_slots"]
    if (handlers := by_stage.get("handlers")) is not None:
        out["handlers"] = handlers.get("results", [])
    if (gen := by_stage.get("generation")) is not None and gen.get("used_llm"):
        out["generation_latency_ms"] = gen.get("latency_ms")
    errors = [
        {"stage": e.stage, "error": e.details["error"]} for e in trace if "error" in e.details
    ]
    if errors:
        out["errors"] = errors
    return out
