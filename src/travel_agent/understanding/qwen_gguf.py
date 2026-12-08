"""Qwen3-1.7B + LoRA as a quantized GGUF (Q8_0), served by llama.cpp on CPU. Needs the `ml` group.

The GGUF is the base model with the adapter merged (scripts/export/export_gguf.py). The prompt is
the same text as in training and in `qwen_local.py`: the shared messages rendered by
`chat_format.render_prompt` (Hugging Face tokenizer at the pinned base revision,
enable_thinking=False), tokenized by that same tokenizer and sent to llama.cpp as token ids. The
chat template stored in the GGUF is never used. Decoding is greedy, constrained by a llama.cpp
grammar built from the decoding JSON Schema, compact (no whitespace, like xgrammar's
`any_whitespace=False`); the output goes through the same `parse_output` as every contender.

The file comes from the Hugging Face Hub at the pinned `understanding.gguf.revision` (downloaded
once into models/hf/), or from the local export in models/gguf/ while the revision is not set.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from travel_agent.core.config import HF_CACHE, PROJECT_ROOT, GgufSettings, get_settings
from travel_agent.core.logging_setup import get_logger
from travel_agent.understanding.base import Prediction, Understander
from travel_agent.understanding.chat_format import render_prompt
from travel_agent.understanding.prompt import InvalidOutputError, build_messages, parse_output
from travel_agent.understanding.schema import decoding_schema

logger = get_logger("qwen_gguf")

GGUF_DIR = PROJECT_ROOT / "models" / "gguf"  # local export (git-ignored)
WARM_UP_TEXT = "hello"  # any short message: only the shared prompt prefix matters


def gguf_settings() -> GgufSettings:
    cfg = get_settings().understanding.gguf
    if cfg is None:
        raise ValueError("understanding.gguf is not set in settings.yaml")
    return cfg


def grammar_text(schema: dict[str, Any] | None = None) -> str:
    """GBNF for the decoding schema, without optional whitespace (compact JSON only)."""
    from llama_cpp.llama_grammar import json_schema_to_gbnf

    gbnf = json_schema_to_gbnf(json.dumps(schema or decoding_schema()))
    compact, n = re.subn(r"(?m)^space ::= .*$", 'space ::= ""', gbnf)
    if n != 1:
        raise RuntimeError("unexpected grammar: no single `space` rule")
    return compact


def file_quant(file: str) -> str:
    """Quantization level in a file name: name-<QUANT>.gguf -> QUANT."""
    stem, sep, quant = file.removesuffix(".gguf").rpartition("-")
    if not sep or not stem:
        raise ValueError(f"{file}: expected <name>-<QUANT>.gguf")
    return quant


def quant_file(file: str, quant: str | None) -> str:
    """File name for another quantization level: name-<QUANT>.gguf -> name-<quant>.gguf."""
    if quant is None:
        return file
    stem, sep, _ = file.removesuffix(".gguf").rpartition("-")
    if not sep:
        raise ValueError(f"{file}: expected <name>-<QUANT>.gguf")
    return f"{stem}-{quant}.gguf"


def resolve_model_path(cfg: GgufSettings | None = None) -> Path:
    """The pinned Hub file (downloaded once), or the local export when no revision is set."""
    cfg = cfg or gguf_settings()
    if cfg.revision is None:
        path = GGUF_DIR / cfg.file
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run scripts/export/export_gguf.py")
        return path
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(cfg.repo, cfg.file, revision=cfg.revision, cache_dir=str(HF_CACHE)))


class GgufUnderstander(Understander):
    def __init__(
        self,
        llama: Any,
        tokenizer: Any,
        *,
        grammar: Any | None,
        max_new_tokens: int = 512,
        name: str = "qwen_gguf",
        model_path: Path | None = None,
    ) -> None:
        self.llama = llama
        self.model_path = model_path
        self.tokenizer = tokenizer
        self.grammar = grammar
        self.max_new_tokens = max_new_tokens
        self.name = name
        self._lock = threading.Lock()  # one llama.cpp context: one generation at a time

    @classmethod
    def from_settings(
        cls, constrained: bool | None = None, quant: str | None = None
    ) -> GgufUnderstander:
        """`quant` picks another quantization level of the same export (benchmark runs)."""
        from llama_cpp import Llama, LlamaGrammar

        from travel_agent.understanding.qwen_local import load_tokenizer

        settings = get_settings()
        cfg = settings.understanding
        gguf = gguf_settings()
        gguf = gguf.model_copy(update={"file": quant_file(gguf.file, quant)})
        path = resolve_model_path(gguf)
        llama = Llama(
            model_path=str(path),
            n_ctx=gguf.n_ctx,
            n_threads=gguf.n_threads,
            seed=settings.seed,
            verbose=False,
        )
        use_grammar = cfg.constrained_decoding if constrained is None else constrained
        model = cls(
            llama,
            load_tokenizer(cfg.base_model, cfg.revision),
            grammar=LlamaGrammar.from_string(grammar_text(), verbose=False)
            if use_grammar
            else None,
            max_new_tokens=settings.max_output_tokens["understanding"],
            model_path=path,
        )
        model.warm_up()
        return model

    def warm_up(self) -> float:
        """One throwaway generation at load, in ms: the shared system prompt (~1,200 tokens) is
        then in llama.cpp's cache, which every later prompt reuses as its prefix, so the first
        user message is not slower than the others."""
        prediction = self.generate(WARM_UP_TEXT)
        logger.info(
            "gguf_warm_up",
            extra={
                "stage": "understanding",
                "model": self.name,
                "latency_ms": prediction.latency_ms,
            },
        )
        return prediction.latency_ms

    def generate(self, text: str, feedback: str | None = None) -> Prediction:
        start = time.perf_counter()
        prompt = render_prompt(self.tokenizer, build_messages(text, feedback))
        ids = list(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        with self._lock:
            out = self.llama.create_completion(
                ids,
                max_tokens=self.max_new_tokens,
                temperature=0.0,  # greedy
                top_k=1,
                repeat_penalty=1.0,
                grammar=self.grammar,
            )
        choice = out["choices"][0]
        raw = choice["text"]
        n_out = int(out["usage"]["completion_tokens"])
        if choice.get("finish_reason") == "length":
            logger.warning(
                "llm_max_tokens_hit",
                extra={"stage": "understanding", "model": self.name, "tokens": n_out},
            )
        latency = (time.perf_counter() - start) * 1000
        try:
            return Prediction(parse_output(raw), True, raw, latency, len(ids), n_out)
        except InvalidOutputError as error:
            return Prediction(None, False, raw, latency, len(ids), n_out, str(error))

    async def predict(self, text: str, feedback: str | None = None) -> Prediction:
        return await asyncio.to_thread(self.generate, text, feedback)
