"""Benchmark-mode prediction run: one raw attempt per query, saved as it goes, resumable.

Each query is sent once with `predict(text)`: no retry prompt, no fallback (the retry prompt is
used only by `RobustUnderstander` in production). Every prediction line is appended and flushed
at once; running the same command again skips the ids already written. A run is resumed only if
its identity (contender, model, revision, model file hash, adapter, provider, decoding settings,
output mode, decoding schema hash, prompt hash) is the same as the one recorded in the .meta.json
file, so a file never mixes two setups. A daily API limit (`DailyLimitReached`) stops the run
cleanly: nothing is written for the query in flight.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from travel_agent.core.jsonl import append_jsonl, completed_ids
from travel_agent.core.rate_limit import DailyLimitReached
from travel_agent.understanding.base import Understander, prediction_record

# Meta fields that must match to resume a run (the rest is run bookkeeping).
IDENTITY_FIELDS = (
    "contender",
    "data",
    "provider",
    "model",
    "revision",
    "model_sha256",
    "adapter",
    "adapter_revision",
    "tokenizer",
    "constrained_decoding",
    "structured_output",
    "output_mode",
    "decoding_schema_sha256",
    "reasoning_effort",
    "temperature",
    "max_output_tokens",
    "threshold",
    "prompt_sha256",
)


class RunMismatchError(RuntimeError):
    """The existing output was produced with another setup: refuse to append to it."""


@dataclass(frozen=True)
class RunResult:
    written: int  # new lines in this invocation
    skipped: int  # ids already in the file
    total: int  # queries in the data file
    stopped: str | None = None  # why the run stopped early (e.g. daily limit), else None

    @property
    def complete(self) -> bool:
        return self.stopped is None and self.written + self.skipped == self.total


def meta_path(out: Path) -> Path:
    return out.with_suffix(".meta.json")


def check_resumable(out: Path, identity: dict[str, Any]) -> None:
    """Raise if `out` already holds predictions made with a different identity."""
    meta_file = meta_path(out)
    if not out.exists() or out.stat().st_size == 0:
        return
    if not meta_file.exists():
        raise RunMismatchError(f"{out} exists without {meta_file.name}: delete it to restart")
    old = json.loads(meta_file.read_text(encoding="utf-8"))
    diff = {
        k: (old.get(k), identity.get(k)) for k in IDENTITY_FIELDS if old.get(k) != identity.get(k)
    }
    if diff:
        raise RunMismatchError(f"{out} was made with other settings {diff}: delete it to restart")


async def run_predictions(
    understander: Understander,
    records: Sequence[dict[str, Any]],
    out: Path,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> RunResult:
    done = completed_ids(out)
    todo = [r for r in records if str(r["id"]) not in done]
    skipped = len(records) - len(todo)
    written = 0
    stopped = None
    for rec in todo:
        try:
            prediction = await understander.predict(str(rec["text"]))
        except DailyLimitReached as error:
            stopped = str(error)
            break
        append_jsonl(out, prediction_record(str(rec["id"]), prediction))
        written += 1
        if progress:
            progress(skipped + written, len(records))
    return RunResult(written, skipped, len(records), stopped)
