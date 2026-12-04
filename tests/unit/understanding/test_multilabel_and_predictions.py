from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from travel_agent.core.schemas import ParsedQuery
from travel_agent.understanding.base import (
    PREDICTION_FIELDS,
    Prediction,
    prediction_record,
    read_predictions,
    write_predictions,
)
from travel_agent.understanding.multilabel import decide, set_f1, tune_threshold
from travel_agent.understanding.training_config import load_training_settings


def test_decide_threshold_fallback_and_cap() -> None:
    probs = np.array(
        [
            [0.9, 0.1, 0.6, 0.0],  # two above 0.5, most probable first
            [0.2, 0.3, 0.1, 0.0],  # none above: argmax
            [0.9, 0.8, 0.7, 0.6],  # capped at 3
        ]
    )
    assert decide(probs, 0.5, max_labels=3) == [[0, 2], [1], [0, 1, 2]]


def test_set_f1() -> None:
    f1, exact = set_f1([{0, 1}, {2}], [{0}, {2}])
    assert f1 == pytest.approx(2 * 2 / (3 + 2))
    assert exact == 0.5


def test_tune_threshold_picks_best_micro_f1() -> None:
    probs = np.array([[0.7, 0.4], [0.2, 0.45], [0.8, 0.1]])
    gold = [{0, 1}, {1}, {0}]
    choice = tune_threshold(probs, gold, [0.3, 0.5, 0.9], max_labels=3)
    assert choice.threshold == 0.3  # keeps 0.4 and 0.45 -> perfect
    assert choice.micro_f1 == 1.0 and choice.exact_match == 1.0
    assert [row[0] for row in choice.grid] == [0.3, 0.5, 0.9]


def test_threshold_grid_values() -> None:
    grid = load_training_settings().xlmr.threshold_grid.values()
    assert grid[0] == 0.05 and grid[-1] == 0.95 and len(grid) == 19


def test_lora_settings_follow_the_spec() -> None:
    lora = load_training_settings().lora
    assert (lora.r, lora.alpha, lora.dropout, lora.learning_rate) == (16, 32, 0.05, 2e-4)
    assert 2 <= lora.num_epochs <= 3 and lora.fp16
    assert set(lora.target_modules) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }


def test_prediction_record_format(tmp_path: Path) -> None:
    parsed = ParsedQuery.model_validate(
        {"requests": [{"subcategory": "weather", "entities": {"destination": "Rome"}}]}
    )
    rows = [
        prediction_record("a", Prediction(parsed, True, "{}", 12.345, 1300, 30)),
        prediction_record("b", Prediction(None, False, "{", 9.0, 1300, 256, "not valid JSON")),
        prediction_record("c", Prediction(parsed, None, "", 3.0, 20, None)),
    ]
    assert tuple(rows[0]) == PREDICTION_FIELDS
    assert rows[0]["prediction"] == {
        "requests": [{"subcategory": "weather", "entities": {"destination": "Rome"}}]
    }
    assert rows[0]["latency_ms"] == 12.3
    assert rows[1]["prediction"] is None and rows[1]["error"] == "not valid JSON"
    path = tmp_path / "p.jsonl"
    assert write_predictions(path, rows) == 3
    assert list(read_predictions(path)) == rows


def test_read_predictions_rejects_other_formats(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text('{"id": "a", "prediction": null}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected fields"):
        list(read_predictions(path))
