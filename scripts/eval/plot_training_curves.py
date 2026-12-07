"""Export the training curves of the LoRA and XLM-R runs as PNGs (reports/figures/).

    uv run --group report python scripts/eval/plot_training_curves.py --mlruns <dir> [<dir> ...]

Reads MLflow file stores (the mlruns/ folders downloaded from Kaggle) directly: one metric per
file, lines "timestamp value step". A run is recognized by its metrics: `eval_micro_f1` ->
XLM-R, `eval_json_valid_rate_unconstrained` -> LoRA. Two panels per run (no shared y-axis):
losses, then the validation metric logged during training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from travel_agent.core.config import PROJECT_ROOT

OUT = PROJECT_ROOT / "reports" / "figures"
SERIES = ("#257de0", "#f47230")  # categorical slots 1-2 (checked for colour-vision deficiency)
TEXT, GRID = "#1f1f1f", "#e6e6e6"


def read_metric(run: Path, name: str) -> tuple[list[int], list[float]]:
    path = run / "metrics" / name
    if not path.exists():
        return [], []
    rows = [line.split() for line in path.read_text("utf-8").splitlines() if line.strip()]
    pairs = sorted((int(r[2]), float(r[1])) for r in rows)
    return [s for s, _ in pairs], [v for _, v in pairs]


def find_runs(mlruns: Path) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for metrics in mlruns.glob("*/*/metrics"):
        run = metrics.parent
        if (metrics / "eval_micro_f1").exists():
            runs["xlmr"] = run
        elif (metrics / "eval_json_valid_rate_unconstrained").exists():
            runs["lora"] = run
    return runs


def _style(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel("training step", color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b0b0b0")
    ax.tick_params(colors=TEXT, labelsize=9)


MARKERS = {SERIES[0]: "o", SERIES[1]: "s"}  # shape as a second cue besides colour


def _line(ax: plt.Axes, x: list[int], y: list[float], color: str, label: str, fmt: str) -> None:
    """One series; its final value goes in the legend (end labels collide when curves meet)."""
    ax.plot(
        x,
        y,
        color=color,
        linewidth=2,
        marker=MARKERS[color],
        markersize=4,
        label=f"{label} (final {format(y[-1], fmt)})",
    )


def plot_run(kind: str, run: Path) -> Path:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    x, y = read_metric(run, "loss")
    _line(left, x, y, SERIES[0], "train loss", ".3f")
    x, y = read_metric(run, "eval_loss")
    _line(left, x, y, SERIES[1], "val loss", ".3f")
    if kind == "lora":
        left.set_yscale("log")
        _style(left, "Qwen3-1.7B + LoRA: loss (assistant tokens only)", "loss (log scale)")
        x, y = read_metric(run, "eval_json_valid_rate_unconstrained")
        _line(right, x, [100 * v for v in y], SERIES[0], "valid JSON", ".1f")
        _style(right, "Unconstrained valid-output rate (val subset)", "%")
        right.set_ylim(0, 105)
    else:
        _style(left, "XLM-R base (multi-label): BCE loss", "loss")
        x, y = read_metric(run, "eval_micro_f1")
        _line(right, x, [100 * v for v in y], SERIES[0], "micro F1", ".1f")
        x, y = read_metric(run, "eval_exact_set_match")
        _line(right, x, [100 * v for v in y], SERIES[1], "exact set", ".1f")
        _style(right, "Validation subcategory metrics (threshold tuned per eval)", "%")
        right.set_ylim(0, 105)
    for ax in (left, right):
        ax.legend(frameon=False, fontsize=9, loc="best")
        ax.margins(x=0.04)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"training_{kind}.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mlruns", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    runs: dict[str, Path] = {}
    for store in args.mlruns:
        runs.update(find_runs(store))
    if not runs:
        raise SystemExit("no LoRA or XLM-R run found")
    for kind, run in sorted(runs.items()):
        print(f"{kind}: {run.name} -> {plot_run(kind, run)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
