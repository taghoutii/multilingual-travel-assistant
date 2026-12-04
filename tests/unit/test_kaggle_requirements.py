"""The Kaggle notebooks install notebooks/requirements.txt: its pins must match uv.lock."""

from __future__ import annotations

import tomllib

from travel_agent.core.config import PROJECT_ROOT


def test_kaggle_pins_match_the_lock_file() -> None:
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text("utf-8"))
    locked = {p["name"]: p["version"] for p in lock["package"]}
    lines = (PROJECT_ROOT / "notebooks" / "requirements.txt").read_text("utf-8").splitlines()
    pins = dict(line.split("==") for line in lines if line and not line.startswith("#"))
    assert pins, "no pins"
    assert "torch" not in pins  # Kaggle's CUDA build is kept
    for name, version in pins.items():
        assert locked.get(name) == version, f"{name}: {version} != uv.lock {locked.get(name)}"
