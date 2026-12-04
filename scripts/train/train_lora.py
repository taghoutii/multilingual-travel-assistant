"""Fine-tune the understanding model with LoRA (Kaggle T4 or any CUDA GPU).

    python scripts/train/train_lora.py --data-dir /kaggle/input/<dataset>
        --output-dir /kaggle/working/lora --mlflow-uri file:/kaggle/working/mlruns
        --hub-repo <user>/<private-repo>

Settings: configs/training.yaml (lora) and settings.yaml (base model, revision). Each example is
the shared prompt rendered by the base model's chat template with enable_thinking=False (the same
function inference uses) followed by the compact gold JSON and the end-of-turn token; the loss is
computed on the answer tokens only (prompt tokens labeled -100). fp16 on GPU; early stopping on
val loss (best checkpoint kept). At every evaluation, and on the full validation set at the end,
the model generates WITHOUT constrained decoding and the JSON-validity rate is logged: raw format
reliability. Params, metrics and artifacts go to MLflow; the adapter is pushed to a private
Hugging Face repo (token: HF_TOKEN) unless --no-push.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from travel_agent.core.config import HF_CACHE, PROJECT_ROOT, get_secrets, get_settings
from travel_agent.core.seed import set_seed
from travel_agent.understanding.chat_format import (
    IGNORE_INDEX,
    check_training_rendering,
    tokenize_example,
    training_texts,
)
from travel_agent.understanding.prompt import system_prompt, target_json
from travel_agent.understanding.tracking import (
    flat_params,
    log_json_artifact,
    log_metrics,
    start_run,
    trainer_callback,
)
from travel_agent.understanding.training_config import load_training_settings

DEFAULT_DATA = PROJECT_ROOT / "data" / "synthetic"
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "lora"


def read_jsonl(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    rows = [{"id": r["id"], "text": r["text"], "label": r["label"]} for r in rows]  # drop meta
    return rows[:limit] if limit else rows


def encode(
    tokenizer: Any, rows: list[dict[str, Any]], max_length: int
) -> tuple[list[dict[str, list[int]]], list[str]]:
    examples, skipped = [], []
    for row in rows:
        prompt, completion = training_texts(tokenizer, row["text"], target_json(row["label"]))
        ex = tokenize_example(tokenizer, prompt, completion, max_length)
        if ex is None:
            skipped.append(row["id"])
        else:
            examples.append(ex)
    return examples, skipped


def collate(pad_id: int) -> Any:
    import torch

    def fn(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        width = max(len(b["input_ids"]) for b in batch)

        def pad(key: str, value: int) -> Any:
            return torch.tensor([b[key] + [value] * (width - len(b[key])) for b in batch])

        return {
            "input_ids": pad("input_ids", pad_id),
            "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", IGNORE_INDEX),
        }

    return fn


def json_validity(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]]
) -> tuple[float, list[Any]]:
    """Generate WITHOUT constrained decoding; share of outputs that parse as a ParsedQuery."""
    from travel_agent.understanding.qwen_local import QwenUnderstander

    if not rows:
        return float("nan"), []
    was_training = model.training
    checkpointing = getattr(model, "is_activation_checkpointing", False)
    if checkpointing:
        model.activation_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    parser = QwenUnderstander(
        model,
        tokenizer,
        constrained=False,
        max_new_tokens=get_settings().max_output_tokens["understanding"],
    )
    outputs = []
    for row in rows:
        p = parser.generate(row["text"])
        outputs.append(
            {"id": row["id"], "valid_json": p.valid_json, "raw": p.raw, "error": p.error}
        )
    model.config.use_cache = False
    if checkpointing:
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    if was_training:
        model.train()
    return sum(bool(o["valid_json"]) for o in outputs) / len(outputs), outputs


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mlflow-uri", default=(PROJECT_ROOT / "mlruns").as_uri())
    parser.add_argument("--hub-repo", help="private Hugging Face repo for the adapter")
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--base-model", help="override (smoke test with a tiny model)")
    parser.add_argument("--revision")
    parser.add_argument("--tokenizer-model", help="tokenizer repo when --base-model is tiny")
    parser.add_argument("--max-steps", type=int, default=-1, help="smoke tests only")
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-val", type=int)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    settings = get_settings()
    cfg = load_training_settings().lora
    set_seed(settings.seed)
    base = args.base_model or settings.understanding.base_model
    revision = args.revision if args.base_model else settings.understanding.revision
    tok_id = args.tokenizer_model or base
    tok_rev = settings.understanding.revision if args.tokenizer_model else revision
    tokenizer = AutoTokenizer.from_pretrained(tok_id, revision=tok_rev, cache_dir=str(HF_CACHE))
    tokenizer.padding_side = "right"

    train_rows = read_jsonl(args.data_dir / "train.jsonl", args.limit_train)
    val_rows = read_jsonl(args.data_dir / "val.jsonl", args.limit_val)
    check_training_rendering(tokenizer, train_rows[0]["text"], target_json(train_rows[0]["label"]))
    train_ds, train_skipped = encode(tokenizer, train_rows, cfg.max_length)
    val_ds, val_skipped = encode(tokenizer, val_rows, cfg.max_length)
    print(
        f"train {len(train_ds)} (skipped {len(train_skipped)}), "
        f"val {len(val_ds)} (skipped {len(val_skipped)})"
    )
    if train_skipped or val_skipped:
        print(f"WARNING: examples longer than max_length={cfg.max_length} were skipped")

    cuda = torch.cuda.is_available()
    fp16 = cfg.fp16 and cuda
    model = AutoModelForCausalLM.from_pretrained(
        base,
        revision=revision,
        dtype=torch.float16 if fp16 else torch.float32,
        cache_dir=str(HF_CACHE),
    )
    model.config.use_cache = False
    if cfg.gradient_checkpointing:
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=list(cfg.target_modules),
        revision=revision,
    )
    model = get_peft_model(model, lora)  # adapter weights stay fp32 (autocast_adapter_dtype)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    rng = random.Random(settings.seed)
    subset = rng.sample(val_rows, min(cfg.json_validity_subset, len(val_rows)))

    class JsonValidity(TrainerCallback):
        def on_evaluate(self, a: Any, state: Any, control: Any, **kw: Any) -> None:
            rate, _ = json_validity(kw["model"], tokenizer, subset)
            log_metrics({"eval_json_valid_rate_unconstrained": rate}, step=state.global_step)
            state.log_history.append(
                {"eval_json_valid_rate_unconstrained": rate, "step": state.global_step}
            )
            print(f"step {state.global_step}: unconstrained JSON validity {rate:.3f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=cfg.num_epochs,
        max_steps=args.max_steps,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_steps=cfg.warmup_ratio,  # a float in [0, 1) is a ratio of total steps
        lr_scheduler_type=cfg.lr_scheduler,
        weight_decay=cfg.weight_decay,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps if args.max_steps < 0 else max(1, args.max_steps),
        save_strategy="steps",
        save_steps=cfg.eval_steps if args.max_steps < 0 else max(1, args.max_steps),
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10 if args.max_steps < 0 else 1,
        fp16=fp16,
        seed=settings.seed,
        data_seed=settings.seed,
        report_to=[],
        remove_unused_columns=False,
        use_cpu=not cuda,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate(tokenizer.pad_token_id),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience),
            JsonValidity(),
            trainer_callback(),
        ],
    )

    import mlflow

    with start_run(args.mlflow_uri, "qwen_lora"):
        params = {
            "base_model": base,
            "revision": revision,
            "tokenizer": tok_id,
            "enable_thinking": False,
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "skipped_too_long": len(train_skipped) + len(val_skipped),
            "prompt_sha256": hashlib.sha256(system_prompt().encode()).hexdigest(),
            "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
            "torch": torch.__version__,
            "max_steps": args.max_steps,
        }
        mlflow.log_params(flat_params("", params) | flat_params("lora", cfg.model_dump()))
        start = time.perf_counter()
        result = trainer.train()
        train_minutes = (time.perf_counter() - start) / 60
        best_eval = trainer.evaluate()
        rate, outputs = json_validity(trainer.model, tokenizer, val_rows)
        summary = {
            "train_loss": result.training_loss,
            "best_eval_loss": best_eval.get("eval_loss"),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "global_steps": trainer.state.global_step,
            "train_minutes": round(train_minutes, 1),
            "val_json_valid_rate_unconstrained": rate,
            "n_val_generated": len(outputs),
        }
        log_metrics({k: v for k, v in summary.items() if k != "best_checkpoint"})
        print(json.dumps(summary, indent=2))

        adapter_dir = args.output_dir / "adapter"
        trainer.model.save_pretrained(str(adapter_dir))
        mlflow.log_artifacts(str(adapter_dir), artifact_path="adapter")
        mlflow.log_artifact(str(PROJECT_ROOT / "configs" / "training.yaml"))
        log_json_artifact(summary, "summary.json", args.output_dir)
        log_json_artifact(outputs, "val_unconstrained_outputs.json", args.output_dir)
        log_json_artifact(trainer.state.log_history, "log_history.json", args.output_dir)

        if args.hub_repo and not args.no_push:
            from huggingface_hub import HfApi

            api = HfApi(token=get_secrets().get("HF_TOKEN"))
            api.create_repo(args.hub_repo, private=True, exist_ok=True)
            api.upload_folder(folder_path=str(adapter_dir), repo_id=args.hub_repo)
            mlflow.set_tag("hub_repo", args.hub_repo)
            print(f"pushed adapter to {args.hub_repo} (private)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
