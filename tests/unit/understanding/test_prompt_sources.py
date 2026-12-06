"""What can reach a model: the annotation guide never, the retry prompt only in production."""

from __future__ import annotations

import re

from travel_agent.core.config import PROJECT_ROOT

CODE = [*(PROJECT_ROOT / "src").rglob("*.py"), *(PROJECT_ROOT / "scripts").rglob("*.py")]


def _files_matching(pattern: str) -> set[str]:
    regex = re.compile(pattern)
    return {
        p.relative_to(PROJECT_ROOT).as_posix()
        for p in CODE
        if regex.search(p.read_text(encoding="utf-8"))
    }


def test_annotation_guide_is_never_read_by_code() -> None:
    # docstrings may cite the guide; no code holds a string or path pointing to it or to docs/
    assert _files_matching(r"[\"'](docs|annotation_guide)\b|/ *[\"']docs[\"']") == set()


def test_retry_prompt_is_built_only_by_the_prompt_module() -> None:
    expected = {"src/travel_agent/understanding/prompt.py"}
    assert _files_matching(r"understanding_retry\.md") == expected


def test_only_the_production_wrapper_passes_feedback() -> None:
    # `feedback=` (the retry note) is only passed in robust.py; benchmark runs call predict(text)
    callers = _files_matching(r"\.predict\([^)]*feedback")
    assert callers == {"src/travel_agent/understanding/robust.py"}


def test_only_the_understanding_prompt_files_are_loaded() -> None:
    prompt_py = (PROJECT_ROOT / "src/travel_agent/understanding/prompt.py").read_text("utf-8")
    assert set(re.findall(r"\"(\w+\.md)\"", prompt_py)) == {
        "understanding.md",
        "understanding_retry.md",
    }
