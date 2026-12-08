"""Train the scope gate and choose nu, gamma and the threshold on validation.

    uv run --group ml python scripts/train/train_scope_gate.py
    uv run --group ml python scripts/train/train_scope_gate.py --push   # upload the saved gate

Fits a One-Class SVM on embeddings of the in-scope training queries (data/synthetic/train.jsonl),
then, for every (nu, gamma) in configs/settings.yaml:
  - threshold = score that accepts `target_in_scope_accept` of the in-scope validation queries
    (data/synthetic/val.jsonl);
  - off-topic rejection on data/synthetic/off_topic.jsonl at that threshold.
Keeps the pair with the highest rejection and saves it to models/<scope_gate.model_file>, with a
.meta.json (threshold, nu, gamma, SHA256 of the three data files, embeddings model and revision,
scikit-learn version: the pickle loads with that version only). No test file is read.
--push uploads the saved gate, its meta and a model card to `scope_gate.repo` (public), writing
the meta first if it is missing (the data files must still hold the training queries), and
prints the commit to pin as `scope_gate.revision`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from travel_agent.core.config import PROJECT_ROOT, get_secrets, get_settings
from travel_agent.core.embeddings import load_embedder
from travel_agent.core.seed import set_seed
from travel_agent.datasets.data_checks import load_jsonl
from travel_agent.gate.language_id import file_sha256
from travel_agent.gate.scope_gate import ScopeGate, meta_path, model_path, tune

SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
DATA_FILES = ("train.jsonl", "val.jsonl", "off_topic.jsonl")


def texts(name: str, in_scope: bool) -> list[str]:
    ds, issues = load_jsonl(SYNTHETIC_DIR / name, "synthetic")
    if issues:
        raise SystemExit(f"{name}: {len(issues)} format errors, run scripts/data/validate_data.py")
    return [str(r["text"]) for r in ds.records if bool(r["in_scope"]) == in_scope]


def write_meta(path: Path) -> dict[str, Any]:
    """The .meta.json of a saved gate; refuses if train.jsonl no longer matches its n_train."""
    settings = get_settings()
    gate = ScopeGate.load(path)
    n_train = len(texts("train.jsonl", True))
    if gate.meta.get("n_train") != n_train:
        raise SystemExit(f"train.jsonl has {n_train} in-scope queries, the gate {gate.meta}")
    meta = {
        "file": path.name,
        "sha256": file_sha256(path),
        "threshold": gate.threshold,
        **{k: v for k, v in gate.meta.items() if k != "grid"},
        "embeddings_revision": settings.embeddings_revision,
        "data_sha256": {name: file_sha256(SYNTHETIC_DIR / name) for name in DATA_FILES},
        "scikit_learn": metadata.version("scikit-learn"),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    meta_path(path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def model_card(meta: dict[str, Any]) -> str:
    return f"""---
license: apache-2.0
tags: [scikit-learn, one-class-svm, sentence-transformers]
---

# travel-agent-scope-gate

Scope gate of a multilingual (fr/en/ar) travel-agency assistant: a One-Class SVM over
`{meta["embeddings_model"]}` embeddings (L2-normalized), fitted on in-scope travel queries only.
A message is in scope when `decision_function` is at or above the threshold.

- Embeddings: `{meta["embeddings_model"]}` @ `{meta["embeddings_revision"]}`
- nu {meta["nu"]}, gamma {meta["gamma"]}, threshold {meta["threshold"]:.6f}
- Validation: {meta["val_in_scope_accept"]:.1%} of in-scope queries accepted,
  {meta["val_off_topic_reject"]:.1%} of off-topic queries rejected
- scikit-learn {meta["scikit_learn"]} (load with that version: the file is a joblib pickle)
- SHA256: `{meta["sha256"]}`
- Code: https://github.com/taghoutii/multilingual-travel-assistant
"""


def push(path: Path) -> None:
    from huggingface_hub import HfApi

    repo = get_settings().scope_gate.repo
    if repo is None:
        raise SystemExit("scope_gate.repo is not set")
    if not path.exists():
        raise SystemExit(f"{path} not found: train the gate first")
    meta_file = meta_path(path)
    meta = json.loads(meta_file.read_text("utf-8")) if meta_file.exists() else write_meta(path)
    readme = path.parent / "scope_gate.README.md"
    readme.write_text(model_card(meta), encoding="utf-8")
    api = HfApi(token=get_secrets().get("HF_TOKEN"))
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    for local, name in ((path, path.name), (meta_file, meta_file.name), (readme, "README.md")):
        info = api.upload_file(
            path_or_fileobj=str(local), path_in_repo=name, repo_id=repo, repo_type="model"
        )
    print(f"uploaded to {repo}; pin scope_gate.revision: {info.oid}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--push", action="store_true", help="upload the saved gate")
    parser.add_argument("--meta", action="store_true", help="only write the saved gate's meta")
    args = parser.parse_args()  # training settings come from configs/settings.yaml
    if args.push:
        push(model_path())
        return 0
    if args.meta:
        print(json.dumps(write_meta(model_path()), indent=2))
        return 0
    settings = get_settings()
    cfg = settings.scope_gate
    set_seed(settings.seed)

    train_in = texts("train.jsonl", True)
    val_in = texts("val.jsonl", True)
    val_off = texts("off_topic.jsonl", False)
    print(f"train in-scope {len(train_in)}, val in-scope {len(val_in)}, off-topic {len(val_off)}")

    embed = load_embedder()
    start = time.perf_counter()
    x_train, x_val_in, x_val_off = (np.asarray(embed(t)) for t in (train_in, val_in, val_off))
    print(f"embedded in {time.perf_counter() - start:.1f}s, dim {x_train.shape[1]}")

    result = tune(
        x_train, x_val_in, x_val_off, cfg.nu_grid, cfg.gamma_grid, cfg.target_in_scope_accept
    )
    print(f"{'nu':>6} {'gamma':>6} {'thresh':>8} {'in acc':>7} {'off rej':>8}")
    for row in result.grid:
        print(
            f"{row.nu:>6} {row.gamma!s:>6} {row.threshold:>8.4f} "
            f"{row.in_scope_accept:>7.3f} {row.off_topic_reject:>8.3f}"
        )
    best = next(r for r in result.grid if (r.nu, r.gamma) == (result.nu, result.gamma))
    print(f"chosen: nu={result.nu} gamma={result.gamma} threshold={result.threshold:.4f}")

    meta = {
        "embeddings_model": settings.embeddings_model,
        "nu": result.nu,
        "gamma": result.gamma,
        "target_in_scope_accept": cfg.target_in_scope_accept,
        "n_train": len(train_in),
        "val_in_scope_accept": best.in_scope_accept,
        "val_off_topic_reject": best.off_topic_reject,
        "grid": [row.__dict__ for row in result.grid],
    }
    path = model_path()
    ScopeGate(result.svm, result.threshold, meta=meta).save(path)
    write_meta(path)
    print(f"saved {path} and {meta_path(path).name}")
    print(json.dumps({k: v for k, v in meta.items() if k != "grid"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
