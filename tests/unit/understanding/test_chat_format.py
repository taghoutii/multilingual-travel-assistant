"""Training and inference renderings with the real Qwen3-1.7B chat template (offline).

tests/fixtures/qwen3_chat_template.jinja is the `chat_template` of Qwen/Qwen3-1.7B at the pinned
revision (Apache-2.0). `TemplateTokenizer` renders it the way transformers does (sandboxed Jinja,
trim_blocks, lstrip_blocks), so the test runs without transformers or a download. When the real
tokenizer is in the local cache, the same check also runs on it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jinja2
import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from travel_agent.understanding.chat_format import (
    IGNORE_INDEX,
    check_training_rendering,
    render_conversation,
    render_prompt,
    tokenize_example,
    training_texts,
)
from travel_agent.understanding.prompt import Message, build_messages, retry_note, target_json

TEMPLATE = Path(__file__).parents[2] / "fixtures" / "qwen3_chat_template.jinja"
EMPTY_THINK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
LABEL = {
    "requests": [
        {"subcategory": "flight_search", "entities": {"origin": "Tunis", "destination": "Paris"}}
    ]
}


class TemplateTokenizer:
    eos_token = "<|im_end|>"

    def __init__(self) -> None:
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
        env.globals["raise_exception"] = self._raise
        self.template = env.from_string(TEMPLATE.read_text("utf-8"))
        self.kwargs_seen: list[dict[str, Any]] = []

    @staticmethod
    def _raise(message: str) -> None:
        raise jinja2.TemplateError(message)

    def apply_chat_template(self, conversation: list[Message], **kwargs: Any) -> str:
        self.kwargs_seen.append(kwargs)
        assert kwargs["tokenize"] is False
        return self.template.render(
            messages=conversation,
            add_generation_prompt=kwargs.get("add_generation_prompt", False),
            enable_thinking=kwargs.get("enable_thinking"),
        )

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}  # one id per character


@pytest.fixture
def tok() -> TemplateTokenizer:
    return TemplateTokenizer()


def test_inference_prompt_ends_with_empty_thinking_block(tok: TemplateTokenizer) -> None:
    prompt = render_prompt(tok, build_messages("vol tunis paris"))
    assert prompt.endswith(EMPTY_THINK)
    assert prompt.startswith("<|im_start|>system\n")
    assert all(k["enable_thinking"] is False for k in tok.kwargs_seen)


def test_training_prompt_is_identical_to_inference_prompt(tok: TemplateTokenizer) -> None:
    text = "vol tunis paris"
    prompt, completion = training_texts(tok, text, target_json(LABEL))
    assert prompt == render_prompt(tok, build_messages(text))
    assert completion == target_json(LABEL) + "<|im_end|>"


@pytest.mark.parametrize(
    "text", ["vol tunis paris", "أريد رحلة إلى باريس غدا", "hotel in Rome\nfor 2 nights"]
)
def test_training_text_matches_full_template_rendering(tok: TemplateTokenizer, text: str) -> None:
    target = target_json(LABEL)
    check_training_rendering(tok, text, target)
    prompt, completion = training_texts(tok, text, target)
    full = render_conversation(
        tok, [*build_messages(text), {"role": "assistant", "content": target}]
    )
    assert full == prompt + completion + "\n"
    assert EMPTY_THINK + target + "<|im_end|>" in full


def test_retry_prompt_uses_the_same_template(tok: TemplateTokenizer) -> None:
    messages = build_messages("vol tunis paris", retry_note("{", "not valid JSON"))
    assert render_prompt(tok, messages).endswith(EMPTY_THINK)


def test_check_fails_when_rendering_differs(tok: TemplateTokenizer) -> None:
    class Thinking(TemplateTokenizer):
        def apply_chat_template(self, conversation: list[Message], **kwargs: Any) -> str:
            return super().apply_chat_template(conversation, **{**kwargs, "enable_thinking": True})

    with pytest.raises(ValueError, match="differs"):
        check_training_rendering(Thinking(), "vol tunis paris", target_json(LABEL))


def test_tokenize_masks_prompt_tokens() -> None:
    tok = TemplateTokenizer()
    ex = tokenize_example(tok, "PROMPT", "ANSWER<|im_end|>", max_length=100)
    assert ex is not None
    n_prompt = len("PROMPT")
    assert ex["labels"][:n_prompt] == [IGNORE_INDEX] * n_prompt
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]
    assert ex["attention_mask"] == [1] * len(ex["input_ids"])


def test_too_long_examples_are_skipped() -> None:
    assert tokenize_example(TemplateTokenizer(), "P" * 10, "A" * 10, max_length=19) is None


def test_real_tokenizer_if_cached() -> None:
    transformers = pytest.importorskip("transformers")
    from travel_agent.core.config import HF_CACHE, get_settings

    cfg = get_settings().understanding
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            cfg.base_model, revision=cfg.revision, cache_dir=str(HF_CACHE), local_files_only=True
        )
    except OSError:
        pytest.skip("tokenizer not in the local cache")
    assert tok.chat_template == TEMPLATE.read_text("utf-8")
    target = target_json(LABEL)
    check_training_rendering(tok, "vol tunis paris", target)
    assert render_prompt(tok, build_messages("vol tunis paris")).endswith(EMPTY_THINK)
