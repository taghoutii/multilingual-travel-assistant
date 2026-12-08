"""GGUF backend (llama.cpp) with a fake llama and a fake tokenizer: offline, no llama_cpp needed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from travel_agent.core.config import GgufSettings
from travel_agent.understanding import qwen_gguf
from travel_agent.understanding.chat_format import render_prompt
from travel_agent.understanding.prompt import build_messages, retry_note
from travel_agent.understanding.qwen_gguf import GgufUnderstander, resolve_model_path

GOOD = '{"requests":[{"subcategory":"weather","entities":{"destination":"Paris"}}]}'
BAD_SLOT = '{"requests":[{"subcategory":"weather","entities":{"origin":"Paris"}}]}'


class FakeTokenizer:
    """Renders messages as plain text; ids = one per character (stands in for Qwen's)."""

    eos_token = "<|im_end|>"

    def apply_chat_template(self, conversation: list[dict[str, str]], **kwargs: Any) -> str:
        assert kwargs == {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        body = "".join(f"<{m['role']}>{m['content']}" for m in conversation)
        return body + "<assistant><think></think>"

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        assert add_special_tokens is False
        return {"input_ids": [ord(c) for c in text]}


class FakeLlama:
    def __init__(self, outputs: list[str], finish_reason: str = "stop") -> None:
        self.outputs = outputs
        self.finish_reason = finish_reason
        self.calls: list[dict[str, Any]] = []

    def create_completion(self, prompt: list[int], **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, **kwargs})
        text = self.outputs[len(self.calls) - 1]
        return {
            "choices": [{"text": text, "finish_reason": self.finish_reason}],
            "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(text) // 4},
        }


def understander(outputs: list[str], **kwargs: Any) -> tuple[GgufUnderstander, FakeLlama]:
    llama = FakeLlama(outputs, **kwargs)
    return GgufUnderstander(llama, FakeTokenizer(), grammar="GRAMMAR", max_new_tokens=512), llama


async def test_prompt_is_the_training_rendering_sent_as_token_ids() -> None:
    model, llama = understander([GOOD])
    prediction = await model.predict("météo à Paris ?")
    expected = render_prompt(FakeTokenizer(), build_messages("météo à Paris ?"))
    call = llama.calls[0]
    assert call["prompt"] == [ord(c) for c in expected]
    assert prediction.input_tokens == len(expected)
    assert call["grammar"] == "GRAMMAR"
    assert call["temperature"] == 0.0 and call["top_k"] == 1 and call["repeat_penalty"] == 1.0
    assert call["max_tokens"] == 512


async def test_valid_output_is_parsed() -> None:
    model, _ = understander([GOOD])
    prediction = await model.predict("météo à Paris ?")
    assert prediction.valid_json is True
    assert prediction.parsed is not None
    assert prediction.parsed.requests[0].entities.destination == "Paris"
    assert prediction.raw == GOOD and prediction.error is None


async def test_slot_outside_the_subcategory_is_invalid() -> None:
    model, _ = understander([BAD_SLOT])
    prediction = await model.predict("météo à Paris ?")
    assert prediction.parsed is None and prediction.valid_json is False
    assert prediction.error


async def test_retry_feedback_goes_into_the_prompt() -> None:
    model, llama = understander([GOOD])
    note = retry_note(BAD_SLOT, "slot origin not allowed")
    await model.predict("météo ?", feedback=note)
    rendered = "".join(chr(i) for i in llama.calls[0]["prompt"])
    assert "météo ?" + note in rendered


async def test_output_cap_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    model, _ = understander(['{"requests":['], finish_reason="length")
    prediction = await model.predict("x")
    assert prediction.parsed is None
    assert any(r.getMessage() == "llm_max_tokens_hit" for r in caplog.records)


def test_warm_up_runs_the_shared_prompt_once() -> None:
    model, llama = understander([GOOD])
    assert model.warm_up() >= 0
    rendered = "".join(chr(i) for i in llama.calls[0]["prompt"])
    assert rendered == render_prompt(FakeTokenizer(), build_messages(qwen_gguf.WARM_UP_TEXT))


def _cfg(**kw: Any) -> GgufSettings:
    return GgufSettings(repo="user/repo", file="model.gguf", **kw)


def test_local_export_used_without_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(qwen_gguf, "GGUF_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="export_gguf"):
        resolve_model_path(_cfg())
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    assert resolve_model_path(_cfg()) == tmp_path / "model.gguf"


def test_pinned_revision_downloads_from_the_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    huggingface_hub = pytest.importorskip("huggingface_hub")
    calls: list[tuple[Any, ...]] = []

    def fake_download(repo: str, file: str, *, revision: str, cache_dir: str) -> str:
        calls.append((repo, file, revision))
        return "/cache/model.gguf"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    assert resolve_model_path(_cfg(revision="abc123")) == Path("/cache/model.gguf")
    assert calls == [("user/repo", "model.gguf", "abc123")]


def test_settings_pin_the_gguf() -> None:
    from travel_agent.core.config import get_settings

    cfg = get_settings().understanding.gguf
    assert cfg is not None
    assert cfg.repo == "pinatcha/travel-agent-qwen3-gguf"
    assert cfg.file.endswith("Q8_0.gguf")


def test_grammar_is_compact() -> None:
    pytest.importorskip("llama_cpp")
    gbnf = qwen_gguf.grammar_text()
    assert 'space ::= ""' in gbnf.splitlines()
    assert '"\\"flight_search\\""' in gbnf


def test_grammar_rejects_a_schema_without_space_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    llama_grammar = pytest.importorskip("llama_cpp.llama_grammar")
    monkeypatch.setattr(llama_grammar, "json_schema_to_gbnf", lambda schema: 'root ::= "x"')
    with pytest.raises(RuntimeError, match="space"):
        qwen_gguf.grammar_text({"type": "string"})


async def test_factory_builds_gguf_with_gpt_oss_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from travel_agent.understanding import factory, llm_api

    model, _ = understander([BAD_SLOT, BAD_SLOT])

    class Fallback:
        name = "gpt_oss"

        async def predict(self, text: str, feedback: str | None = None) -> Any:
            fallback_model, _ = understander([GOOD])
            fallback_model.name = "gpt_oss"
            return await fallback_model.predict(text, feedback)

    monkeypatch.setattr(GgufUnderstander, "from_settings", classmethod(lambda cls: model))
    monkeypatch.setattr(
        llm_api.ApiUnderstander, "from_settings", classmethod(lambda cls, *a, **k: Fallback())
    )
    robust, info = factory.build_understander("qwen_gguf")
    assert (info.backend, info.primary, info.fallback, info.device) == (
        "qwen_gguf",
        "qwen_gguf",
        "gpt_oss",
        "cpu",
    )
    parsed = await robust.parse("météo à Paris ?")
    assert json.loads(parsed.model_dump_json())["requests"][0]["subcategory"] == "weather"


def test_quant_file_names_another_level() -> None:
    name = "qwen3-1.7b-travel-lora-Q4_K_M.gguf"
    assert qwen_gguf.quant_file(name, None) == name
    assert qwen_gguf.quant_file(name, "Q8_0") == "qwen3-1.7b-travel-lora-Q8_0.gguf"
    with pytest.raises(ValueError, match="QUANT"):
        qwen_gguf.quant_file("model.gguf", "Q8_0")


def test_file_quant_reads_the_level() -> None:
    assert qwen_gguf.file_quant("qwen3-1.7b-travel-lora-Q8_0.gguf") == "Q8_0"
    assert qwen_gguf.file_quant("qwen3-1.7b-travel-lora-Q4_K_M.gguf") == "Q4_K_M"
    with pytest.raises(ValueError, match="QUANT"):
        qwen_gguf.file_quant("model.gguf")
