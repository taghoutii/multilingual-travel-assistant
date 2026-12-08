"""Model files of the gates: fastText downloaded on first use and checked by hash; the scope gate
from the local file or the pinned Hub revision. Offline (file:// URL, fake Hub download)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from travel_agent.core.config import get_settings
from travel_agent.gate import language_id, scope_gate


def _patch_settings(monkeypatch: pytest.MonkeyPatch, module: Any, **sections: Any) -> None:
    settings = get_settings()
    update = {
        name: getattr(settings, name).model_copy(update=values) for name, values in sections.items()
    }
    patched = settings.model_copy(update=update)
    monkeypatch.setattr(module, "get_settings", lambda: patched)


def test_settings_pin_the_gate_models() -> None:
    settings = get_settings()
    assert settings.embeddings_revision is not None and len(settings.embeddings_revision) == 40
    assert settings.language_id.sha256 is not None and len(settings.language_id.sha256) == 64
    assert settings.scope_gate.repo == "pinatcha/travel-agent-scope-gate"


def test_fasttext_is_downloaded_once_and_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "remote.ftz"
    source.write_bytes(b"model bytes")
    digest = hashlib.sha256(b"model bytes").hexdigest()
    _patch_settings(monkeypatch, language_id, language_id={"sha256": digest})
    target = tmp_path / "models" / "lid.ftz"

    assert language_id.ensure_model(target, url=source.as_uri()) == target
    assert target.read_bytes() == b"model bytes"
    source.unlink()  # present now: no second download
    assert language_id.ensure_model(target, url=source.as_uri()) == target


def test_fasttext_with_a_wrong_hash_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "remote.ftz"
    source.write_bytes(b"other bytes")
    _patch_settings(monkeypatch, language_id, language_id={"sha256": "0" * 64})
    target = tmp_path / "lid.ftz"
    with pytest.raises(RuntimeError, match="sha256"):
        language_id.ensure_model(target, url=source.as_uri())
    assert not target.exists() and not target.with_suffix(".part").exists()


def test_scope_gate_local_without_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_settings(monkeypatch, scope_gate, scope_gate={"revision": None})
    assert scope_gate.resolve_model_path() == scope_gate.model_path()


def test_scope_gate_from_the_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    _patch_settings(monkeypatch, scope_gate, scope_gate={"revision": "abc123"})
    calls: list[tuple[str, str, str]] = []

    def fake_download(repo: str, file: str, *, revision: str, cache_dir: str) -> str:
        calls.append((repo, file, revision))
        return "/cache/scope_gate.joblib"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    assert scope_gate.resolve_model_path() == Path("/cache/scope_gate.joblib")
    assert calls == [("pinatcha/travel-agent-scope-gate", "scope_gate.joblib", "abc123")]


def test_meta_path() -> None:
    assert scope_gate.meta_path(Path("m/scope_gate.joblib")) == Path("m/scope_gate.meta.json")
