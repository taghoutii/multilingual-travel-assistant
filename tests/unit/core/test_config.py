from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from travel_agent.core.config import SETTINGS_PATH, Secrets, load_settings, read_yaml


def _write_settings(tmp_path: Path, **changes: object) -> Path:
    raw = read_yaml(SETTINGS_PATH)
    for dotted, value in changes.items():
        node = raw
        *parents, leaf = dotted.split("__")
        for key in parents:
            node = node[key]
        node[leaf] = value
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_repo_settings_load() -> None:
    settings = load_settings()
    assert settings.max_sub_requests == 3
    assert settings.eval_reference_date == date(2026, 12, 1)
    assert settings.handlers.timeout_s == 5.0
    assert settings.handlers.retries == 1
    generation = settings.models["generation"]
    assert generation.model == "openai/gpt-oss-120b"
    assert generation.provider == "groq"
    assert generation.temperature == 0.2


def test_judge_family_must_differ_from_generator(tmp_path: Path) -> None:
    path = _write_settings(tmp_path, models__ragas_judge__family="gpt-oss")
    with pytest.raises(ValidationError, match="different model family"):
        load_settings(path)


def test_unknown_provider_rejected(tmp_path: Path) -> None:
    path = _write_settings(tmp_path, models__generation__provider="nope")
    with pytest.raises(ValidationError, match="unknown provider"):
        load_settings(path)


def test_unknown_key_rejected(tmp_path: Path) -> None:
    path = _write_settings(tmp_path, typo_key=1)
    with pytest.raises(ValidationError):
        load_settings(path)


def test_secrets_read_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    secrets = Secrets(_env_file=None)
    assert secrets.get("GROQ_API_KEY") == "test-key"
    assert secrets.get("GEMINI_API_KEY") is None
    assert "test-key" not in repr(secrets)


def test_stage_settings_load() -> None:
    settings = load_settings()
    assert settings.language_id.model == "lid.176.ftz"
    assert 0 < settings.language_id.unsupported_min_prob <= 1
    assert settings.scope_gate.target_in_scope_accept == 0.97
    assert "scale" in settings.scope_gate.gamma_grid


def test_understanding_settings() -> None:
    cfg = load_settings().understanding
    assert cfg.base_model == "Qwen/Qwen3-1.7B"
    assert cfg.revision.startswith("70d244c")
    assert cfg.enable_thinking is False
    assert cfg.constrained_decoding is True
    assert cfg.retries == 1 and cfg.fallback_role == "understanding_api"


def test_thinking_cannot_be_enabled(tmp_path: Path) -> None:
    path = _write_settings(tmp_path, understanding__enable_thinking=True)
    with pytest.raises(ValidationError):
        load_settings(path)


def test_unknown_fallback_role_rejected(tmp_path: Path) -> None:
    path = _write_settings(tmp_path, understanding__fallback_role="nope")
    with pytest.raises(ValidationError, match="fallback_role"):
        load_settings(path)


def test_output_caps_and_provider_limits() -> None:
    settings = load_settings()
    assert settings.max_output_tokens["understanding"] == 512
    assert set(settings.max_output_tokens) >= {"understanding", "generation", "llm_knowledge"}
    groq = settings.providers["groq"].limits
    assert (groq.requests_per_minute, groq.tokens_per_minute) == (30, 8000)
    assert settings.understanding.api_reasoning_effort == "low"


def test_missing_output_cap_is_rejected(tmp_path: Path) -> None:
    path = _write_settings(tmp_path, max_output_tokens={"understanding": 512})
    with pytest.raises(ValidationError, match="max_output_tokens"):
        load_settings(path)
