"""Per-run JSONL log of API calls, and daily usage read back from those logs.

One line per call (after its retries): timestamp (UTC), run, provider, model, stage, input /
output / reasoning tokens, latency (final attempt's request only), wait (pacing and retry
backoff before it), attempts, final status, finish_reason, whether the output
cap was hit, and the error. Cost is computed from these lines in Phase 4 (configs/costs.yaml).
The logs of every run of the day are summed to seed the daily request and token counters, so a
resumed run knows how much of the provider's daily quota is already used.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from travel_agent.core.config import PROJECT_ROOT, get_settings

API_LOG_FIELDS = (
    "timestamp",
    "run",
    "provider",
    "model",
    "stage",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "latency_ms",
    "wait_ms",
    "attempts",
    "status",
    "finish_reason",
    "hit_max_tokens",
    "error",
)


def api_log_dir() -> Path:
    return PROJECT_ROOT / get_settings().api_log_dir


class ApiCallLog:
    """Append-only JSONL file; each line is flushed at once (safe to interrupt)."""

    def __init__(self, path: Path, run: str | None = None) -> None:
        self.path = path
        self.run = run or path.stem
        self._lock = threading.Lock()

    @classmethod
    def for_run(cls, run: str, directory: Path | None = None) -> ApiCallLog:
        return cls((directory or api_log_dir()) / f"{run}.jsonl", run)

    def write(self, **fields: Any) -> dict[str, Any]:
        record = {name: fields.get(name) for name in API_LOG_FIELDS}
        record["timestamp"] = record["timestamp"] or datetime.now(UTC).isoformat(
            timespec="milliseconds"
        )
        record["run"] = self.run
        unknown = set(fields) - set(API_LOG_FIELDS)
        if unknown:
            raise ValueError(f"unknown API log fields: {sorted(unknown)}")
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


@dataclass(frozen=True)
class Usage:
    requests: int = 0
    tokens: int = 0


def usage_since(directory: Path, provider: str, since: datetime) -> Usage:
    """Requests and tokens sent to `provider` at or after `since` (aware datetime), all runs."""
    requests = tokens = 0
    if not directory.is_dir():
        return Usage()
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    when = datetime.fromisoformat(row["timestamp"])
                except (ValueError, KeyError, TypeError):
                    continue  # a line cut by an interruption
                if row.get("provider") != provider or when < since:
                    continue
                requests += int(row.get("attempts") or 1)
                tokens += int(row.get("input_tokens") or 0) + int(row.get("output_tokens") or 0)
    return Usage(requests, tokens)
