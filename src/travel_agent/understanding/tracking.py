"""MLflow helpers for the training scripts (file store; needs the `ml` group)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

EXPERIMENT = "understanding"


def start_run(tracking_uri: str, run_name: str) -> Any:
    # File store (one folder per run, merged locally by copying): MLflow 3 keeps it in
    # maintenance mode and needs an explicit opt-in.
    if tracking_uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    return mlflow.start_run(run_name=run_name)


def flat_params(prefix: str, values: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(flat_params(name, value))
        else:
            out[name] = json.dumps(value) if isinstance(value, list | tuple) else str(value)
    return out


def log_metrics(metrics: dict[str, Any], step: int | None = None) -> None:
    import mlflow

    clean = {
        k: float(v)
        for k, v in metrics.items()
        if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
    }
    if clean:
        mlflow.log_metrics(clean, step=step)


def log_json_artifact(obj: Any, name: str, directory: Path) -> None:
    import mlflow

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(path))


def trainer_callback() -> Any:
    """transformers TrainerCallback that sends every numeric log entry to the active MLflow run."""
    from transformers import TrainerCallback

    class MlflowMetrics(TrainerCallback):
        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> None:
            if logs:
                log_metrics(dict(logs), step=state.global_step)

    return MlflowMetrics()
