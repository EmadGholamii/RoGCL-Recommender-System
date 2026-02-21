"""Regenerate the archived course charts; no model training is performed."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.facecolor": "white",
                     "axes.facecolor": "white", "axes.labelcolor": "#25354a",
                     "text.color": "#25354a", "axes.grid": False})
BLUE, TEAL, GRAY = "#2563eb", "#0f766e", "#64748b"


def finish(fig, filename, subtitle="Historical output — test-set model selection; not a new held-out result."):
    fig.text(0.018, 0.015, subtitle, fontsize=9, color=GRAY)
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    fig.savefig(FIGURES / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def bars(ax, labels, recall, ndcg):
    x = np.arange(len(labels))
    ax.bar(x - .18, recall, .35, color=BLUE, label="Recall@20")
    ax.bar(x + .18, ndcg, .35, color=TEAL, label="NDCG@20")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, .30)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=.20)
    ax.set_axisbelow(True)


def main():
    history = pd.read_csv(RESULTS / "historical_training.csv")
    complexity = pd.read_csv(RESULTS / "historical_complexity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].plot(history.epoch, history.training_loss, color=BLUE, linewidth=2)
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(history.epoch, history.test_recall, color=TEAL, linewidth=2)
    axes[1].set(title="Recall@20 during training", xlabel="Epoch", ylabel="Test Recall@20")
    axes[2].bar(complexity.embedding_dim.astype(str), complexity.mean_epoch_seconds, color=[BLUE, TEAL], width=.55)
    axes[2].set(title="Mean epoch time", xlabel="Embedding dimension", ylabel="Seconds")
    axes[2].bar_label(axes[2].containers[0], fmt="%.3f s", padding=3)
    axes[2].set_ylim(0, 3.3)
    for ax in axes:
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    finish(fig, "convergence_and_complexity.png")

    ablation = pd.read_csv(RESULTS / "historical_ablation.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    bars(ax, ["Full", "w/o Local", "w/o Global", "w/o InfoBN"], ablation.test_recall, ablation.test_ndcg)
    ax.set_title("Component ablation (original experiment)")
    ax.legend(loc="upper center", ncol=2, frameon=False)
    finish(fig, "ablation.png")

    grid = pd.read_csv(RESULTS / "historical_tuning.csv").sort_values("test_recall")
    labels = [f"q={r.svd_q:g}  |  t={r.tau:g}  |  w={r.lambda1:g}" for r in grid.itertuples()]
    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    colors = [GRAY] * (len(grid) - 1) + [TEAL]
    bars_h = ax.barh(labels, grid.test_recall, color=colors)
    ax.bar_label(bars_h, fmt="%.4f", padding=4)
    ax.set(xlabel="Test Recall@20", title="Original grid search")
    ax.set_xlim(0, .27)
    finish(fig, "hyperparameter_tuning.png")

    robust = pd.read_csv(RESULTS / "historical_robustness.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, scenario, title in [(a, "noise", "Injected training noise"), (b, "density", "Retained training interactions")]:
        sub = robust[robust.scenario == scenario]
        bars(ax, [f"{i:.0%}" for i in sub.ratio], sub.test_recall, sub.test_ndcg)
        ax.set_title(title)
    a.legend(loc="upper center", frameon=False, ncol=2)
    finish(fig, "robustness.png")


if __name__ == "__main__":
    main()
