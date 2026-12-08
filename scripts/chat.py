"""Chat with the pipeline in the terminal and print the per-stage trace (manual testing).

    uv run --group ml python scripts/chat.py [--backend B] [--today 2026-12-01]
                                             [--no-trace] [--full-trace] [--log-level WARNING]
    B = model A backend: qwen_gguf | qwen_lora | gpt_oss (default: understanding.backend)

Commands: /reset starts a new session, /quit exits. Real API calls are made (Groq for model B,
OpenWeatherMap, ExchangeRate-API; Groq for model A with gpt_oss): they use the shared free quota.
Every API call is written to the run's API call log (outputs/api_calls/).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, date, datetime
from typing import Any

from travel_agent.core.api_log import ApiCallLog
from travel_agent.core.config import get_settings
from travel_agent.core.logging_setup import setup_logging
from travel_agent.pipeline.context import StageTrace, TurnResponse
from travel_agent.pipeline.pipeline import build_pipeline, new_session_id


def _short(value: Any, width: int = 150) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) <= width else text[: width - 3] + "..."


def _stage_summary(stage: StageTrace) -> str:
    d = stage.details
    if stage.stage == "language_id":
        lang, detected, prob = d.get("lang"), d.get("detected"), d.get("confidence")
        return f"lang={lang} detected={detected} p={prob} ({d.get('reason')})"
    if stage.stage == "scope_gate":
        pending = " +pending" if d.get("with_pending_clarification") else ""
        return (
            f"in_scope={d.get('in_scope')} score={d.get('score')} thr={d.get('threshold')}{pending}"
        )
    if stage.stage == "understanding":
        attempts = d.get("attempts", [])
        tries = ", ".join(
            f"{a['model']}:{'ok' if a['valid'] else 'invalid'} {a['latency_ms']}ms"
            for a in attempts
        )
        mem = d.get("memory", {})
        return (
            f"path={d.get('path')} [{tries}] rss={mem.get('rss_mb')}MB "
            f"peak={mem.get('peak_rss_mb')}MB parsed={_short(d.get('parsed'), 110)}"
        )
    if stage.stage == "normalization":
        return _short(d.get("requests"))
    if stage.stage == "dialogue_state":
        keys = ("carried_over", "defaults_applied", "missing_slots", "pending_clarification")
        return _short({k: d[k] for k in keys if k in d})
    if stage.stage == "routing":
        return _short(d.get("routes"))
    if stage.stage == "handlers":
        return "; ".join(
            f"{r['subcategory']}={r['status']} ({r['source']}"
            + (f", {r['latency_ms']}ms)" if "latency_ms" in r else ")")
            for r in d.get("results", [])
        )
    if stage.stage == "generation":
        if not d.get("used_llm"):
            return "template reply (no LLM call)"
        if "error" in d:
            return f"error: {d['error']}"
        return (
            f"{d.get('model')} {d.get('latency_ms')}ms in={d.get('input_tokens')} "
            f"out={d.get('output_tokens')} finish={d.get('finish_reason')}"
        )
    return _short(d)


def print_trace(response: TurnResponse, full: bool) -> None:
    print("  ---- trace " + "-" * 60)
    for stage in response.trace:
        print(
            f"  {stage.stage:<15}{stage.status:<6}{stage.latency_ms:>9.1f} ms  "
            f"{_stage_summary(stage)}"
        )
        if full:
            print(
                "    "
                + json.dumps(stage.details, ensure_ascii=False, indent=2).replace("\n", "\n    ")
            )
    total = sum(s.latency_ms for s in response.trace)
    print(f"  {'total':<21}{total:>9.1f} ms")


def force_utf8() -> None:
    """UTF-8 on stdin, stdout and stderr, so Arabic and accents print in a Windows console
    (whose default code page, e.g. cp1252, cannot encode them) and when output is redirected."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


async def main(args: argparse.Namespace) -> None:
    setup_logging(args.log_level)
    today = date.fromisoformat(args.today) if args.today else None
    print(
        f"loading the pipeline (model A backend: "
        f"{args.backend or get_settings().understanding.backend}) ..."
    )
    call_log = ApiCallLog.for_run(f"chat_{datetime.now(UTC):%Y%m%dT%H%M%S}")
    pipeline = build_pipeline(
        backend=args.backend,
        today=(lambda: today) if today else None,
        call_log=call_log,
    )
    info = pipeline.deps.understanding_info
    print(
        f"model A ready: {info.get('primary')} on {info.get('device')}, "
        f"loaded in {info.get('load_s')} s, rss={info.get('rss_mb_after_load')} MB, "
        f"peak={info.get('peak_rss_mb_after_load')} MB"
    )
    print("type a message (/reset for a new session, /quit to exit)")
    session = new_session_id()
    try:
        while True:
            try:
                message = (await asyncio.to_thread(input, "\nyou> ")).strip()
            except EOFError:
                break
            if not message:
                continue
            if message == "/quit":
                break
            if message == "/reset":
                pipeline.reset(session)
                session = new_session_id()
                print("(new session)")
                continue
            response = await pipeline.run_turn(session, message)
            print(f"\nassistant> {response.answer}")
            if not args.no_trace:
                print_trace(response, args.full_trace)
    finally:
        await pipeline.aclose()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--backend",
        choices=["qwen_gguf", "qwen_lora", "gpt_oss"],
        help="model A backend (default: understanding.backend in settings.yaml)",
    )
    parser.add_argument("--today", help="reference date YYYY-MM-DD (default: today)")
    parser.add_argument("--no-trace", action="store_true", help="print the answer only")
    parser.add_argument("--full-trace", action="store_true", help="print every stage's details")
    parser.add_argument("--log-level", default="WARNING", help="JSON logs on stderr")
    return parser.parse_args(argv)


if __name__ == "__main__":
    force_utf8()  # before anything is printed or logged
    asyncio.run(main(parse_args()))
