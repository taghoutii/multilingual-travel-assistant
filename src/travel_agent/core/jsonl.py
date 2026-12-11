"""JSONL files: reading datasets, and resumable output written one line per item.

`read_jsonl` reads a data file (one JSON object per non-blank line). The writers serve the
prediction runs (benchmark) and the RAGAS run (generation eval): a run that stops (daily API
limit, crash, Ctrl-C) is resumed by running the same command; items whose id is already in the
file are skipped, and a last line cut by an interruption is removed before appending.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def iter_jsonl(
    path: Path, bad_lines: list[tuple[int, str]] | None = None
) -> Iterator[tuple[int, dict[str, Any]]]:
    """(line number, object) for each non-blank line.

    A line that is not a JSON object raises ValueError, unless `bad_lines` is given: then
    (line number, reason) is appended to it and the line is skipped.
    """
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                reason = None if isinstance(obj, dict) else "not an object"
            except json.JSONDecodeError as exc:
                reason = str(exc)
            if reason is None:
                yield n, obj
            elif bad_lines is None:
                raise ValueError(f"{path.name} line {n}: {reason}")
            else:
                bad_lines.append((n, reason))


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """All objects of a JSONL file (the first `limit` if given); a bad line raises ValueError."""
    rows = [obj for _, obj in iter_jsonl(path)]
    return rows[:limit] if limit else rows


def repair_tail(path: Path) -> int:
    """Drop a trailing partial line (no newline or not valid JSON). Returns bytes removed."""
    if not path.exists():
        return 0
    data = path.read_bytes()
    keep = len(data)
    if data and not data.endswith(b"\n"):
        keep = data.rfind(b"\n") + 1
    else:
        last_start = data.rfind(b"\n", 0, max(0, keep - 1)) + 1
        last = data[last_start:keep].strip()
        if last:
            try:
                json.loads(last)
            except ValueError:
                keep = last_start
    if keep < len(data):
        with path.open("r+b") as f:
            f.truncate(keep)
    return len(data) - keep


def completed_ids(path: Path, key: str = "id") -> set[str]:
    """Ids already written to `path` (after repairing a partial last line)."""
    if not path.exists():
        return set()
    repair_tail(path)
    done: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                done.add(str(json.loads(line)[key]))
    return done


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append one row and flush it to disk at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
