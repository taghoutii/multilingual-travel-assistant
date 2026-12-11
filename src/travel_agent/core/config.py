"""Load runtime settings (configs/settings.yaml) and secrets (.env)."""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(os.environ.get("TRAVEL_AGENT_ROOT", Path(__file__).resolve().parents[3]))
CONFIG_DIR = PROJECT_ROOT / "configs"
SETTINGS_PATH = CONFIG_DIR / "settings.yaml"
HF_CACHE = PROJECT_ROOT / "models" / "hf"  # Hugging Face downloads (git-ignored)


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HandlerSettings(_Frozen):
    timeout_s: float = Field(gt=0)
    retries: int = Field(ge=0)


class ServiceSettings(_Frozen):
    base_url: str
    api_key_env: str


class LLMClientSettings(_Frozen):
    timeout_s: float = Field(gt=0)
    max_retries: int = Field(ge=0)  # for 429, 5xx and timeouts
    backoff_base_s: float = Field(ge=0)
    backoff_max_s: float = Field(ge=0)


class RateLimits(_Frozen):
    """Client-side pacing for one provider. None = not enforced locally."""

    requests_per_minute: int | None = Field(default=None, gt=0)
    tokens_per_minute: int | None = Field(default=None, gt=0)
    requests_per_day: int | None = Field(default=None, gt=0)
    tokens_per_day: int | None = Field(default=None, gt=0)
    day_timezone: str = "UTC"  # when the provider's daily quota resets (midnight in this zone)


class ProviderSettings(_Frozen):
    base_url: str
    api_key_env: str
    limits: RateLimits = RateLimits()


class ModelSettings(_Frozen):
    provider: str
    model: str | None
    family: str
    temperature: float = Field(default=0.0, ge=0, le=2)
    # gpt-oss: low | medium | high; Gemini (OpenAI-compatible endpoint) also minimal | none
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None


class LanguageIdSettings(_Frozen):
    model: str
    sha256: str | None = None  # expected hash of the downloaded file (the URL has no version)
    unsupported_min_prob: float = Field(gt=0, le=1)
    keep_previous_below: float = Field(ge=0, le=1)


class ScopeGateSettings(_Frozen):
    model_file: str
    repo: str | None = None  # Hugging Face repo holding model_file and its .meta.json
    revision: str | None = None  # Hub commit; None = the local file in models/
    target_in_scope_accept: float = Field(gt=0, le=1)
    nu_grid: list[float] = Field(min_length=1)
    gamma_grid: list[float | Literal["scale", "auto"]] = Field(min_length=1)


class GgufSettings(_Frozen):
    """Merged Qwen + LoRA, quantized GGUF served with llama.cpp (llama-cpp-python) on CPU."""

    repo: str  # Hugging Face repo holding the file
    file: str  # file name, also used for the local export in models/gguf/
    revision: str | None = None  # Hub commit; None = use the local export (before the upload)
    n_ctx: int = Field(default=2048, ge=512)  # prompt (~1,250 tokens) + output cap
    n_threads: int | None = Field(default=None, ge=1)  # None = llama.cpp default


class UnderstandingSettings(_Frozen):
    backend: Literal["qwen_gguf", "qwen_lora", "gpt_oss"] = "qwen_gguf"  # production model A
    base_model: str
    revision: str
    enable_thinking: Literal[False] = False  # thinking is never used (training = inference)
    constrained_decoding: bool = True
    adapter: str | None = None
    adapter_revision: str | None = None
    gguf: GgufSettings | None = None
    api_reasoning_effort: Literal["low", "medium", "high"] | None = None
    retries: int = Field(ge=0)
    fallback_role: str | None = None


class TurnLogSettings(_Frozen):
    enabled: bool = False
    path: str = "logs/turns.jsonl"  # relative to the project root


class ServingSettings(_Frozen):
    stage_timeout_s: float | None = Field(default=None, gt=0)  # None = no per-stage timeout
    session_idle_minutes: float = Field(default=60, gt=0)
    max_sessions: int = Field(default=1000, ge=1)
    turn_log: TurnLogSettings = TurnLogSettings()


class GenerationEvalSettings(_Frozen):
    """Generation evaluation: model B scored on stored pipeline answers."""

    n_queries: int = Field(default=100, ge=1)  # in-scope test queries, stratified
    n_unavailable: int = Field(default=10, ge=0)  # injected failures: handler -> unavailable
    n_error: int = Field(default=10, ge=0)  # injected failures: handler -> error
    numeric_rel_tolerance: float = Field(default=0.01, ge=0)  # numeric grounding
    relevancy_strictness: int = Field(default=1, ge=1)  # RAGAS questions per answer
    faithful_bins: tuple[float, float] = (0.5, 0.9)  # < 0.5 no, < 0.9 partly, else yes
    calibration_size: int = Field(default=30, ge=1)


CALL_TYPES = ("understanding", "generation", "llm_knowledge", "ragas_judge")


class Settings(_Frozen):
    seed: int
    log_level: str = "INFO"
    max_sub_requests: int = Field(ge=1)
    eval_reference_date: date
    handlers: HandlerSettings
    services: dict[str, ServiceSettings]
    llm_client: LLMClientSettings
    providers: dict[str, ProviderSettings]
    models: dict[str, ModelSettings]
    max_output_tokens: dict[str, int]
    api_log_dir: str
    understanding: UnderstandingSettings
    embeddings_model: str
    embeddings_revision: str | None = None  # Hub commit; None = latest
    language_id: LanguageIdSettings
    scope_gate: ScopeGateSettings
    serving: ServingSettings = ServingSettings()
    generation_eval: GenerationEvalSettings = GenerationEvalSettings()

    @model_validator(mode="after")
    def _check_models(self) -> Settings:
        for role, cfg in self.models.items():
            if cfg.provider not in self.providers:
                raise ValueError(f"models.{role}: unknown provider {cfg.provider!r}")
        for service in ("openweathermap", "exchangerate"):
            if service not in self.services:
                raise ValueError(f"services.{service} is required")
        for role in ("generation", "ragas_judge"):
            if role not in self.models:
                raise ValueError(f"models.{role} is required")
        missing = [c for c in CALL_TYPES if c not in self.max_output_tokens]
        if missing or any(v <= 0 for v in self.max_output_tokens.values()):
            raise ValueError(f"max_output_tokens needs positive values for {list(CALL_TYPES)}")
        fallback = self.understanding.fallback_role
        if fallback is not None and fallback not in self.models:
            raise ValueError(f"understanding.fallback_role: unknown model role {fallback!r}")
        if self.models["ragas_judge"].family == self.models["generation"].family:
            raise ValueError("models.ragas_judge must be a different model family than generation")
        return self


class Secrets(BaseSettings):
    """API keys, read from the environment or .env. Missing keys stay None."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    openweather_api_key: SecretStr | None = None
    exchangerate_api_key: SecretStr | None = None
    hf_token: SecretStr | None = None

    def get(self, env_name: str) -> str | None:
        """Return the secret stored under an environment variable name, e.g. 'GROQ_API_KEY'."""
        value = getattr(self, env_name.lower(), None)
        return value.get_secret_value() if isinstance(value, SecretStr) else None


def read_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    return Settings.model_validate(read_yaml(path))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


@lru_cache(maxsize=1)
def get_secrets() -> Secrets:
    return Secrets()
