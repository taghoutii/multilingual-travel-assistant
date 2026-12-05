"""Fine-tune XLM-R as a multi-label subcategory classifier (benchmark contender).

    python scripts/train/train_xlmr.py --data-dir /kaggle/input/<dataset>
        --output-dir /kaggle/working/xlmr --mlflow-uri file:/kaggle/working/mlruns
        --hub-repo <user>/<private-repo>

Same train/val files as the LoRA run, subcategory labels only: one sigmoid output per
subcategory (taxonomy order), BCE loss. At each evaluation the decision threshold is tuned on
val (best micro F1 over label sets; an empty set falls back to the most probable label; at most
max_sub_requests labels); early stopping and the best checkpoint use that val micro F1, not the
val loss (BCE can stay near the label-prior level while the label ranking improves). The model
and xlmr_meta.json (labels, threshold) are saved, logged to MLflow, and pushed to a private
Hugging Face repo unless --no-push.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from travel_agent.core.config import HF_CACHE, PROJECT_ROOT, get_secrets, get_settings
from travel_agent.core.seed import set_seed
from travel_agent.core.taxonomy import get_taxonomy
from travel_agent.understanding.multilabel import tune_threshold
from travel_agent.understanding.tracking import (
    flat_params,
    log_json_artifact,
    log_metrics,
    start_run,
    trainer_callback,
)
from travel_agent.understanding.training_config import load_training_settings
from travel_agent.understanding.xlmr import META_FILE

DEFAULT_DATA = PROJECT_ROOT / "data" / "synthetic"
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "xlmr"


def read_rows(path: Path, labels: list[str], limit: int | None) -> list[dict[str, Any]]:
    index = {name: i for i, name in enumerate(labels)}
    rows = []
    for line in path.open(encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            gold = sorted({index[r["subcategory"]] for r in rec["label"]["requests"]})
            rows.append({"id": rec["id"], "text": rec["text"], "gold": gold})
    return rows[:limit] if limit else rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mlflow-uri", default=(PROJECT_ROOT / "mlruns").as_uri())
    parser.add_argument("--hub-repo")
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--model", help="override (smoke test with a tiny model)")
    parser.add_argument("--revision")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-val", type=int)
    args = parser.parse_args()

    import numpy as np
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    settings = get_settings()
    cfg = load_training_settings().xlmr
    set_seed(settings.seed)
    labels = list(get_taxonomy().subcategories)
    model_id = args.model or cfg.model
    revision = args.revision if args.model else cfg.revision

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=str(HF_CACHE))
    train_rows = read_rows(args.data_dir / "train.jsonl", labels, args.limit_train)
    val_rows = read_rows(args.data_dir / "val.jsonl", labels, args.limit_val)

    def encode(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for row in rows:
            enc = tokenizer(row["text"], truncation=True, max_length=cfg.max_length)
            target = [0.0] * len(labels)
            for i in row["gold"]:
                target[i] = 1.0
            out.append({**enc, "labels": target})
        return out

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        labels_t = torch.tensor([b.pop("labels") for b in batch], dtype=torch.float32)
        padded = tokenizer.pad(batch, return_tensors="pt")
        return {**padded, "labels": labels_t}

    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        revision=revision,
        num_labels=len(labels),
        problem_type="multi_label_classification",  # sigmoid per label + BCE loss
        id2label=dict(enumerate(labels)),
        label2id={name: i for i, name in enumerate(labels)},
        cache_dir=str(HF_CACHE),
    )
    grid = cfg.threshold_grid.values()

    def compute_metrics(pred: Any) -> dict[str, float]:
        logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        probs = 1 / (1 + np.exp(-np.asarray(logits, dtype=np.float64)))
        gold = [set(np.flatnonzero(row > 0.5).tolist()) for row in np.asarray(pred.label_ids)]
        choice = tune_threshold(probs, gold, grid, settings.max_sub_requests)
        return {
            "micro_f1": choice.micro_f1,
            "exact_set_match": choice.exact_match,
            "threshold": choice.threshold,
        }

    cuda = torch.cuda.is_available()
    steps_mode = args.max_steps > 0
    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=cfg.num_epochs,
        max_steps=args.max_steps,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_batch_size,
        warmup_steps=cfg.warmup_ratio,  # a float in [0, 1) is a ratio of total steps
        weight_decay=cfg.weight_decay,
        eval_strategy="steps" if steps_mode else "epoch",
        save_strategy="steps" if steps_mode else "epoch",
        eval_steps=args.max_steps if steps_mode else None,
        save_steps=args.max_steps if steps_mode else 500,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_micro_f1",
        greater_is_better=True,
        logging_steps=10 if not steps_mode else 1,
        fp16=cfg.fp16 and cuda,
        seed=settings.seed,
        data_seed=settings.seed,
        report_to=[],
        use_cpu=not cuda,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encode(train_rows),
        eval_dataset=encode(val_rows),
        data_collator=collate,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience),
            trainer_callback(),
        ],
    )

    import mlflow

    with start_run(args.mlflow_uri, "xlmr"):
        mlflow.log_params(
            flat_params(
                "",
                {
                    "model": model_id,
                    "revision": revision,
                    "n_train": len(train_rows),
                    "n_val": len(val_rows),
                    "labels": labels,
                    "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
                    "torch": torch.__version__,
                    "max_steps": args.max_steps,
                },
            )
            | flat_params("xlmr", cfg.model_dump())
        )
        start = time.perf_counter()
        result = trainer.train()
        minutes = (time.perf_counter() - start) / 60
        logits = trainer.predict(trainer.eval_dataset).predictions
        probs = 1 / (1 + np.exp(-np.asarray(logits, dtype=np.float64)))
        choice = tune_threshold(
            probs,
            [set(r["gold"]) for r in val_rows],
            cfg.threshold_grid.values(),
            settings.max_sub_requests,
        )
        summary = {
            "train_loss": result.training_loss,
            "train_minutes": round(minutes, 1),
            "threshold": choice.threshold,
            "val_micro_f1": choice.micro_f1,
            "val_exact_set_match": choice.exact_match,
        }
        log_metrics(summary)
        print(json.dumps(summary, indent=2))

        model_dir = args.output_dir / "model"
        trainer.save_model(str(model_dir))
        tokenizer.save_pretrained(str(model_dir))
        meta = {
            "labels": labels,
            "threshold": choice.threshold,
            "max_length": cfg.max_length,
            "base_model": model_id,
            "revision": revision,
            "threshold_grid": choice.grid,
        }
        (model_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
        log_json_artifact(summary, "summary.json", args.output_dir)
        log_json_artifact(trainer.state.log_history, "log_history.json", args.output_dir)

        if args.hub_repo and not args.no_push:
            from huggingface_hub import HfApi

            api = HfApi(token=get_secrets().get("HF_TOKEN"))
            api.create_repo(args.hub_repo, private=True, exist_ok=True)
            api.upload_folder(folder_path=str(model_dir), repo_id=args.hub_repo)
            mlflow.set_tag("hub_repo", args.hub_repo)
            print(f"pushed model to {args.hub_repo} (private)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
