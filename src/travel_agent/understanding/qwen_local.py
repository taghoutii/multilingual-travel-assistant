"""Local Qwen parser (base model prompted zero-shot, or base + LoRA adapter). Needs the `ml` group.

Prompt: the shared messages rendered with the tokenizer's chat template and enable_thinking=False
(understanding/chat_format.py, the same function training uses). Greedy decoding (temperature 0).
With `constrained=True`, generation is constrained by the decoding JSON Schema through xgrammar,
in compact form (no whitespace), so the output is schema-valid by construction unless it is cut
by the output cap (settings max_output_tokens.understanding; hitting it is logged).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from travel_agent.core.config import HF_CACHE, get_secrets, get_settings
from travel_agent.core.logging_setup import get_logger
from travel_agent.understanding.base import Prediction, Understander
from travel_agent.understanding.chat_format import render_prompt
from travel_agent.understanding.prompt import (
    InvalidOutputError,
    build_messages,
    compact_json,
    parse_output,
)
from travel_agent.understanding.schema import decoding_schema

logger = get_logger("qwen_local")


def pick_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(model_id: str, revision: str | None = None) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=str(HF_CACHE))


def load_model(
    model_id: str,
    revision: str | None = None,
    adapter: str | None = None,
    adapter_revision: str | None = None,
    device: str | None = None,
) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    device = device or pick_device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=dtype, cache_dir=str(HF_CACHE)
    ).to(device)
    if adapter:
        from peft import PeftModel

        # merged for inference: same compute as the base model, so latencies are comparable
        # private repo: HF_TOKEN from .env (None -> huggingface_hub's own login, if any)
        token = get_secrets().get("HF_TOKEN")
        model = PeftModel.from_pretrained(model, adapter, revision=adapter_revision, token=token)
        model = model.merge_and_unload()
    model.eval()
    return model


class QwenUnderstander(Understander):
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        constrained: bool = True,
        max_new_tokens: int = 256,
        name: str = "qwen",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.constrained = constrained
        self.max_new_tokens = max_new_tokens
        self.name = name
        self._grammar = self._compile_grammar() if constrained else None
        self._stop_ids = sorted(
            {
                tokenizer.convert_tokens_to_ids(t)
                for t in (tokenizer.eos_token, "<|im_end|>", "<|endoftext|>")
                if t in tokenizer.get_vocab()
            }
        )

    @classmethod
    def from_settings(
        cls,
        *,
        with_adapter: bool,
        constrained: bool | None = None,
        base_model: str | None = None,
        revision: str | None = None,
        tokenizer_model: str | None = None,
        adapter: str | None = None,
        device: str | None = None,
    ) -> QwenUnderstander:
        """Base or base + adapter from settings; overrides are for smoke tests (tiny model)."""
        cfg = get_settings().understanding
        base = base_model or cfg.base_model
        rev = revision if base_model else cfg.revision
        adapter_id = adapter or (cfg.adapter if with_adapter else None)
        if with_adapter and not adapter_id:
            raise ValueError("understanding.adapter is not set (train the LoRA adapter first)")
        # tokenizer_model: tiny test model paired with the real tokenizer at the pinned revision
        tokenizer = load_tokenizer(
            tokenizer_model or base, cfg.revision if tokenizer_model else rev
        )
        model = load_model(base, rev, adapter_id, None if adapter else cfg.adapter_revision, device)
        return cls(
            model,
            tokenizer,
            constrained=cfg.constrained_decoding if constrained is None else constrained,
            max_new_tokens=get_settings().max_output_tokens["understanding"],
            name="qwen_lora" if with_adapter else "qwen_prompted",
        )

    def _compile_grammar(self) -> Any:
        import xgrammar as xgr

        vocab_size = self.model.config.vocab_size
        info = xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=vocab_size)
        compiler = xgr.GrammarCompiler(info)
        return compiler.compile_json_schema(
            compact_json(decoding_schema()), any_whitespace=False, separators=(",", ":")
        )

    def generate(self, text: str, feedback: str | None = None) -> Prediction:
        import torch

        start = time.perf_counter()
        prompt = render_prompt(self.tokenizer, build_messages(text, feedback))
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        processors: list[Any] = []
        if self._grammar is not None:
            import xgrammar as xgr

            processors.append(
                xgr.contrib.hf.LogitsProcessor(self._grammar)
            )  # stateful: new each call
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                logits_processor=processors,
                eos_token_id=self._stop_ids,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        n_in = int(inputs["input_ids"].shape[1])
        new_ids = output[0, n_in:]
        n_out = int(new_ids.shape[0])
        if n_out >= self.max_new_tokens:
            logger.warning(
                "llm_max_tokens_hit",
                extra={"stage": "understanding", "model": self.name, "tokens": n_out},
            )
        raw = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        latency = (time.perf_counter() - start) * 1000
        try:
            parsed = parse_output(raw)
            return Prediction(parsed, True, raw, latency, n_in, n_out)
        except InvalidOutputError as error:
            return Prediction(None, False, raw, latency, n_in, n_out, str(error))

    async def predict(self, text: str, feedback: str | None = None) -> Prediction:
        return await asyncio.to_thread(self.generate, text, feedback)
