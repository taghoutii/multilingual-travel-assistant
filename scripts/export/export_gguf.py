"""Export Qwen3-1.7B + LoRA to a quantized GGUF for llama.cpp (CPU serving).

    uv run --group ml --group export python scripts/export/export_gguf.py          # export
    ... export_gguf.py --quant Q4_K_M                                              # other level
    uv run --group ml --group export python scripts/export/export_gguf.py --push   # upload

Steps (everything under models/, git-ignored):
1. Merge: base model at `understanding.revision` + adapter at `understanding.adapter_revision`,
   loaded in fp32 on CPU, merged with peft, saved in fp16 with the tokenizer
   (models/gguf/merged-fp16/).
2. Convert: llama.cpp's `convert_hf_to_gguf.py` (with its own gguf-py) at LLAMA_CPP_COMMIT, the
   llama.cpp version bundled in the pinned llama-cpp-python wheel -> fp16 GGUF.
3. Quantize: the level of `understanding.gguf.file` (Q8_0) or --quant, with llama.cpp's quantizer
   (llama-cpp-python, no compiler or binary needed)
   -> models/gguf/<understanding.gguf.file>, plus a .meta.json with sources, versions and SHA256.
--push uploads that one GGUF (same --quant), its meta and a model card to `understanding.gguf.repo`
(public) and prints the commit to pin as `understanding.gguf.revision`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from travel_agent.core.config import get_secrets, get_settings
from travel_agent.understanding.qwen_gguf import GGUF_DIR, file_quant, gguf_settings, quant_file

LLAMA_CPP_COMMIT = "f5e6915c28f10330885fcb9243a93ae98d3115ab"  # vendored by llama-cpp-python 0.3.38
LLAMA_CPP_PYTHON = "0.3.38"
SOURCE_DIR = GGUF_DIR / f"llama.cpp-{LLAMA_CPP_COMMIT[:12]}"
MERGED_DIR = GGUF_DIR / "merged-fp16"
QUANTS = {"Q4_K_M": "LLAMA_FTYPE_MOSTLY_Q4_K_M", "Q8_0": "LLAMA_FTYPE_MOSTLY_Q8_0"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_converter() -> Path:
    """llama.cpp's converter (script, conversion/, gguf-py/) at LLAMA_CPP_COMMIT, cached."""
    script = SOURCE_DIR / "convert_hf_to_gguf.py"
    if script.exists():
        return script
    url = f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_CPP_COMMIT}"
    print(f"downloading llama.cpp {LLAMA_CPP_COMMIT[:12]} (converter only)")
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    prefix = f"llama.cpp-{LLAMA_CPP_COMMIT}/"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            name = member.name.removeprefix(prefix)
            if not member.isfile() or not (
                name == "convert_hf_to_gguf.py" or name.startswith(("conversion/", "gguf-py/"))
            ):
                continue
            target = SOURCE_DIR / name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            assert source is not None
            target.write_bytes(source.read())
    return script


def merge() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from travel_agent.understanding.qwen_local import load_tokenizer

    cfg = get_settings().understanding
    if not cfg.adapter or not cfg.adapter_revision:
        raise SystemExit("understanding.adapter and adapter_revision must be pinned")
    from travel_agent.core.config import HF_CACHE

    base = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, revision=cfg.revision, dtype=torch.float32, cache_dir=str(HF_CACHE)
    )
    token = get_secrets().get("HF_TOKEN")
    model = PeftModel.from_pretrained(
        base, cfg.adapter, revision=cfg.adapter_revision, token=token
    ).merge_and_unload()
    model = model.to(torch.float16)
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    model.save_pretrained(MERGED_DIR, safe_serialization=True)
    load_tokenizer(cfg.base_model, cfg.revision).save_pretrained(MERGED_DIR)


def convert(script: Path, out: Path) -> None:
    subprocess.run(
        [sys.executable, str(script), str(MERGED_DIR), "--outfile", str(out), "--outtype", "f16"],
        check=True,
    )


def quantize(source: Path, out: Path, quant: str) -> None:
    import llama_cpp

    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = getattr(llama_cpp, QUANTS[quant])
    params.nthread = 0  # all cores
    code = llama_cpp.llama_model_quantize(
        str(source).encode(), str(out).encode(), llama_cpp.byref(params)
    )
    if code != 0:
        raise SystemExit(f"quantization failed (code {code})")


def model_card(meta: dict[str, Any]) -> str:
    return f"""---
license: apache-2.0
base_model: {meta["base_model"]}
tags: [gguf, llama.cpp, qwen3, lora]
---

# travel-agent-qwen3-gguf

Query-understanding model of a multilingual (fr/en/ar) travel-agency assistant: Qwen3-1.7B with
a LoRA adapter merged, quantized to {meta["quantization"]} for llama.cpp on CPU. Given the
project's system prompt, it answers with one compact JSON object (`ParsedQuery`: 1 to 3
requests, each with a subcategory and its slots).

- Base model: `{meta["base_model"]}` @ `{meta["base_revision"]}`
- Adapter: `{meta["adapter"]}` @ `{meta["adapter_revision"]}`
- llama.cpp: `{meta["llama_cpp_commit"]}` (llama-cpp-python {meta["llama_cpp_python"]})
- SHA256: `{meta["sha256"]}`
- Code and system prompt: https://github.com/taghoutii/multilingual-travel-assistant

Use the prompt format of training: the Qwen3 chat template with `enable_thinking=False`, and
constrained decoding with the project's JSON schema.
"""


def push(path: Path, meta_file: Path, meta: dict[str, Any]) -> None:
    from huggingface_hub import HfApi

    repo = gguf_settings().repo
    api = HfApi(token=get_secrets().get("HF_TOKEN"))
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    readme = GGUF_DIR / "README.md"
    readme.write_text(model_card(meta), encoding="utf-8")
    info = api.upload_folder(
        repo_id=repo,
        folder_path=str(GGUF_DIR),
        allow_patterns=[path.name, meta_file.name, readme.name],
        commit_message=f"{meta['quantization']} GGUF of Qwen3-1.7B + LoRA",
    )
    print(f"uploaded to {repo}; pin understanding.gguf.revision: {info.oid}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--push", action="store_true", help="upload the existing export")
    parser.add_argument("--keep-intermediate", action="store_true", help="keep fp16 files")
    parser.add_argument("--quant", choices=sorted(QUANTS), help="default: understanding.gguf.file")
    args = parser.parse_args()

    if metadata.version("llama-cpp-python") != LLAMA_CPP_PYTHON:
        raise SystemExit(f"llama-cpp-python {LLAMA_CPP_PYTHON} expected (LLAMA_CPP_COMMIT)")
    cfg = get_settings().understanding
    quant = args.quant or file_quant(gguf_settings().file)
    if quant not in QUANTS:
        raise SystemExit(f"unknown quantization {quant}: one of {sorted(QUANTS)}")
    out = GGUF_DIR / quant_file(gguf_settings().file, quant)
    meta_file = out.with_suffix(".meta.json")
    if args.push:
        if not out.exists():
            raise SystemExit(f"{out} not found: run the export first")
        push(out, meta_file, json.loads(meta_file.read_text("utf-8")))
        return 0

    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    f16 = GGUF_DIR / "merged-f16.gguf"
    timings = {}
    for step, run in (
        ("merge_s", merge),
        ("convert_s", lambda: convert(fetch_converter(), f16)),
        ("quantize_s", lambda: quantize(f16, out, quant)),
    ):
        start = time.perf_counter()
        run()
        timings[step] = round(time.perf_counter() - start, 1)
        print(f"{step}: {timings[step]}")
    meta = {
        "file": out.name,
        "quantization": quant,
        "sha256": sha256(out),
        "size_mb": round(out.stat().st_size / 2**20, 1),
        "f16_size_mb": round(f16.stat().st_size / 2**20, 1),
        "base_model": cfg.base_model,
        "base_revision": cfg.revision,
        "adapter": cfg.adapter,
        "adapter_revision": cfg.adapter_revision,
        "merge": "fp32 merge on CPU (peft merge_and_unload), saved in fp16",
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "llama_cpp_python": LLAMA_CPP_PYTHON,
        "versions": {name: metadata.version(name) for name in ("torch", "transformers", "peft")},
        "timings": timings,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not args.keep_intermediate:
        f16.unlink()
        shutil.rmtree(MERGED_DIR)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
