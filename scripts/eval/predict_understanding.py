"""Write predictions of one understanding contender in the shared format (benchmark mode).

    uv run --group ml python scripts/eval/predict_understanding.py --contender qwen_lora --data <f>
    uv run python scripts/eval/predict_understanding.py --contender gpt_oss --data <jsonl>

Contenders: qwen_prompted, qwen_lora, qwen_gguf (llama.cpp on CPU), gpt_oss, xlmr. Each
query gets one raw attempt: no retry and no fallback (the retry prompt is never used here). Local
Qwen uses constrained decoding unless --no-constrained (debugging only). Only in-scope records are
predicted.

Output: outputs/predictions/<contender>_<data>.jsonl (qwen_gguf: qwen_gguf_<quant>_<data>.jsonl,
the level of understanding.gguf.file or --gguf-quant), one line per query written as it goes, and
a .meta.json file with the run identity (contender, provider, exact model id, revision or API
model name, decoding settings, output mode, decoding schema hash, prompt hash, package versions)
and one entry per invocation.
Resume: run the same command again; ids already written are skipped. The run refuses to resume
if the identity changed (delete the file to restart). gpt_oss also writes every API call to
outputs/api_calls/<contender>_<data>.jsonl; when the provider's daily limit is reached the run
stops cleanly (exit code 3) and is resumed the next day with the same command.
--base-model / --tokenizer-model / --adapter override settings.yaml (smoke tests); --xlmr-model
names the fine-tuned XLM-R (Hugging Face repo or local dir), required for that contender.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import platform
import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from travel_agent.core.api_log import ApiCallLog
from travel_agent.core.config import PROJECT_ROOT, get_settings
from travel_agent.core.jsonl import read_jsonl
from travel_agent.core.seed import set_seed
from travel_agent.understanding.base import Understander
from travel_agent.understanding.prompt import system_prompt
from travel_agent.understanding.runner import (
    RunMismatchError,
    check_resumable,
    meta_path,
    run_predictions,
)
from travel_agent.understanding.schema import decoding_schema, schema_sha256

CONTENDERS = ("qwen_prompted", "qwen_lora", "qwen_gguf", "gpt_oss", "xlmr")
OUT_DIR = PROJECT_ROOT / "outputs" / "predictions"
EXIT_DAILY_LIMIT = 3


def load_records(path: Path, limit: int | None) -> list[dict[str, Any]]:
    records = [rec for rec in read_jsonl(path) if rec.get("in_scope")]
    return records[:limit] if limit else records


def hub_commit(repo: str | None, revision: str | None = None) -> str | None:
    """Commit hash of a Hugging Face repo (None for local folders or without network)."""
    if not repo or Path(repo).exists():
        return None
    try:
        from huggingface_hub import HfApi

        return str(HfApi().model_info(repo, revision=revision).sha)
    except Exception:
        return None


def build(args: argparse.Namespace, run: str) -> tuple[Understander, dict[str, Any]]:
    settings = get_settings()
    cfg = settings.understanding
    if args.contender in ("qwen_prompted", "qwen_lora"):
        from travel_agent.understanding.qwen_local import QwenUnderstander

        understander = QwenUnderstander.from_settings(
            with_adapter=args.contender == "qwen_lora",
            constrained=not args.no_constrained,
            base_model=args.base_model,
            revision=args.revision,
            tokenizer_model=args.tokenizer_model,
            adapter=args.adapter,
            device=args.device,
        )
        adapter = args.adapter or (cfg.adapter if args.contender == "qwen_lora" else None)
        adapter_rev = None if args.adapter else cfg.adapter_revision
        info = {
            "provider": "local (transformers)",
            "model": args.base_model or cfg.base_model,
            "revision": args.revision if args.base_model else cfg.revision,
            "model_commit": getattr(understander.model.config, "_commit_hash", None),
            "tokenizer": args.tokenizer_model or args.base_model or cfg.base_model,
            "adapter": adapter,
            "adapter_revision": adapter_rev,
            "adapter_commit": hub_commit(adapter, adapter_rev),
            "constrained_decoding": understander.constrained,
            "output_mode": "json_schema_constrained" if understander.constrained else "free_text",
            "decoding_schema_sha256": schema_sha256(
                decoding_schema() if understander.constrained else None
            ),
            "max_output_tokens": understander.max_new_tokens,
            "device": str(understander.model.device),
        }
        return understander, info
    if args.contender == "qwen_gguf":
        from travel_agent.understanding.qwen_gguf import GgufUnderstander, gguf_settings

        gguf = GgufUnderstander.from_settings(
            constrained=not args.no_constrained, quant=args.gguf_quant
        )
        assert gguf.model_path is not None
        gcfg = gguf_settings()
        return gguf, {
            "provider": "local (llama.cpp)",
            "model": gcfg.repo,
            "revision": gcfg.revision,  # None = local export in models/gguf/
            "model_file": gguf.model_path.name,
            "model_sha256": file_sha256(gguf.model_path),
            "tokenizer": cfg.base_model,
            "tokenizer_revision": cfg.revision,
            "constrained_decoding": gguf.grammar is not None,
            "output_mode": "json_schema_grammar" if gguf.grammar is not None else "free_text",
            "decoding_schema_sha256": schema_sha256(
                decoding_schema() if gguf.grammar is not None else None
            ),
            "max_output_tokens": gguf.max_new_tokens,
            "device": "cpu",
            "n_threads": gguf.llama.n_threads,
            "cpu": platform.processor(),
        }
    if args.contender == "gpt_oss":
        from travel_agent.understanding.llm_api import ApiUnderstander

        log = ApiCallLog.for_run(run)
        api = ApiUnderstander.from_settings(call_log=log)
        model_cfg = settings.models["understanding_api"]
        return api, {
            "provider": model_cfg.provider,
            "model": model_cfg.model,
            "revision": None,  # API model: the served model name is recorded per invocation
            "structured_output": api.output_mode,
            "output_mode": api.output_mode,
            "decoding_schema_sha256": None,  # JSON mode: no schema enforced at generation
            "reasoning_effort": api.reasoning_effort,
            "temperature": model_cfg.temperature,
            "max_output_tokens": api.max_tokens,
            "api_call_log": str(log.path.relative_to(PROJECT_ROOT)),
        }
    from travel_agent.understanding.xlmr import XlmrUnderstander

    model_dir = args.xlmr_model
    if not model_dir:
        raise SystemExit("--xlmr-model is required for the xlmr contender")
    xlmr = XlmrUnderstander.load(model_dir, args.device)
    return xlmr, {
        "provider": "local (transformers)",
        "model": model_dir,
        "revision": getattr(xlmr.model.config, "_commit_hash", None),
        "threshold": xlmr.threshold,
        "output_mode": "classifier",
        "decoding_schema_sha256": None,
        "device": str(xlmr.model.device),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "peft", "xgrammar", "llama-cpp-python", "openai"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            out[name] = metadata.version(name)
    return out


def write_meta(out: Path, meta: dict[str, Any]) -> None:
    meta_path(out).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--contender", choices=CONTENDERS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-constrained", action="store_true", help="debugging only")
    parser.add_argument("--base-model")
    parser.add_argument("--revision")
    parser.add_argument("--tokenizer-model")
    parser.add_argument("--adapter")
    parser.add_argument("--xlmr-model", help="fine-tuned XLM-R: Hugging Face repo or local dir")
    parser.add_argument("--device")
    parser.add_argument("--gguf-quant", help="qwen_gguf: another quantization level, e.g. Q4_K_M")
    args = parser.parse_args()

    set_seed(get_settings().seed)
    records = load_records(args.data, args.limit)
    run_name = args.contender
    if args.contender == "qwen_gguf":
        from travel_agent.understanding.qwen_gguf import file_quant, gguf_settings

        run_name += f"_{(args.gguf_quant or file_quant(gguf_settings().file)).lower()}"
    out = args.out or OUT_DIR / f"{run_name}_{args.data.stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    understander, info = build(args, out.stem)
    identity = {
        "contender": args.contender,
        "data": args.data.name,
        "prompt_sha256": hashlib.sha256(system_prompt().encode()).hexdigest(),
        "retry_and_fallback": False,
        **info,
    }
    try:
        check_resumable(out, identity)
    except RunMismatchError as error:
        print(error, file=sys.stderr)
        return 2
    old = json.loads(meta_path(out).read_text("utf-8")) if meta_path(out).exists() else {}
    invocations: list[dict[str, Any]] = list(old.get("invocations", [])) if out.exists() else []
    started = datetime.now(UTC).isoformat(timespec="seconds")
    meta = {**identity, "status": "running", "versions": versions(), "invocations": invocations}
    write_meta(out, meta)

    def progress(i: int, n: int) -> None:
        if i % 25 == 0 or i == n:
            print(f"{i}/{n}", flush=True)

    start = time.perf_counter()
    result = asyncio.run(run_predictions(understander, records, out, progress=progress))
    served = sorted(getattr(understander, "served_models", set()))
    invocations.append(
        {
            "started": started,
            "wall_time_s": round(time.perf_counter() - start, 1),
            "written": result.written,
            "skipped": result.skipped,
            "stopped": result.stopped,
            **({"api_models_served": served} if served else {}),
        }
    )
    status = "complete" if result.complete else ("stopped" if result.stopped else "partial")
    write_meta(
        out,
        {
            **meta,
            "status": status,
            "n": result.written + result.skipped,
            "n_expected": result.total,
        },
    )
    print(f"{result.written} new, {result.skipped} already done, {result.total} queries -> {out}")
    if result.stopped:
        print(f"STOPPED: {result.stopped}. Run the same command after the reset to resume.")
        return EXIT_DAILY_LIMIT
    return 0


if __name__ == "__main__":
    sys.exit(main())
