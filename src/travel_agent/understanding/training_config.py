"""Training settings (configs/training.yaml) for the LoRA and XLM-R contenders."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from travel_agent.core.config import CONFIG_DIR, read_yaml

TRAINING_PATH = CONFIG_DIR / "training.yaml"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LoraSettings(_Frozen):
    r: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    target_modules: list[str] = Field(min_length=1)
    learning_rate: float = Field(gt=0)
    num_epochs: float = Field(gt=0)
    max_length: int = Field(gt=0)
    per_device_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    lr_scheduler: str
    weight_decay: float = Field(ge=0)
    eval_steps: int = Field(gt=0)
    early_stopping_patience: int = Field(gt=0)
    gradient_checkpointing: bool
    fp16: bool
    json_validity_subset: int = Field(ge=0)


class ThresholdGrid(_Frozen):
    start: float = Field(gt=0, lt=1)
    stop: float = Field(gt=0, lt=1)
    step: float = Field(gt=0)

    def values(self) -> list[float]:
        n = round((self.stop - self.start) / self.step)
        return [round(self.start + i * self.step, 6) for i in range(n + 1)]


class XlmrSettings(_Frozen):
    model: str
    revision: str
    num_epochs: float = Field(gt=0)
    learning_rate: float = Field(gt=0)
    max_length: int = Field(gt=0)
    per_device_batch_size: int = Field(gt=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    weight_decay: float = Field(ge=0)
    early_stopping_patience: int = Field(gt=0)
    fp16: bool
    threshold_grid: ThresholdGrid


class TrainingSettings(_Frozen):
    lora: LoraSettings
    xlmr: XlmrSettings


def load_training_settings(path: Path = TRAINING_PATH) -> TrainingSettings:
    return TrainingSettings.model_validate(read_yaml(path))
