"""Common interface of the understanding contenders and the shared prediction format.

Every contender implements `predict(text) -> Prediction` (one raw attempt, measured as is: this is
what the benchmark records) and inherits `parse(text) -> ParsedQuery`. Retries and fallbacks are
added only by `RobustUnderstander` (understanding/robust.py), never in benchmark runs.

Prediction files (one JSON line per query, same format for all four contenders):
    {"id", "prediction": ParsedQuery | null, "valid_json": bool | null, "latency_ms",
     "input_tokens", "output_tokens", "error"}
`valid_json` is null for contenders that do not generate JSON (XLM-R); `error` says why
`prediction` is null.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from travel_agent.core.schemas import ParsedQuery
from travel_agent.understanding.prompt import InvalidOutputError

PREDICTION_FIELDS = (
    "id",
    "prediction",
    "valid_json",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "error",
)


@dataclass(frozen=True)
class Prediction:
    parsed: ParsedQuery | None
    valid_json: bool | None
    raw: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


class Understander(ABC):
    name: str = "understander"

    @abstractmethod
    async def predict(self, text: str, feedback: str | None = None) -> Prediction:
        """One attempt. `feedback` is appended to the user message (retry only)."""

    async def parse(self, text: str) -> ParsedQuery:
        prediction = await self.predict(text)
        if prediction.parsed is None:
            raise InvalidOutputError(prediction.error or "invalid output")
        return prediction.parsed


def prediction_record(record_id: str, prediction: Prediction) -> dict[str, Any]:
    parsed = prediction.parsed
    return {
        "id": record_id,
        "prediction": None if parsed is None else parsed.model_dump(mode="json", exclude_none=True),
        "valid_json": prediction.valid_json,
        "latency_ms": round(prediction.latency_ms, 1),
        "input_tokens": prediction.input_tokens,
        "output_tokens": prediction.output_tokens,
        "error": prediction.error,
    }


def write_predictions(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
    return n


def read_predictions(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if tuple(row) != PREDICTION_FIELDS:
                    raise ValueError(f"{path.name}: unexpected fields {list(row)}")
                yield row
