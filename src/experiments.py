"""Reproduce the five course experiments with a held-out test protocol."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import Config, set_seed
from .dataset import RoGCLDataset
from .metrics import evaluate_model
from .model import RoGCL, VARIANTS
from .trainer import RoGCLTrainer


def run_one(data_path, config, variant="RoGCL-Full", noise=0.0, keep=1.0, minimum=10,
            verbose=True):
    set_seed(config.seed)
    data = RoGCLDataset(data_path, seed=config.seed, device=config.device,
                        noise_ratio=noise, keep_ratio=keep, min_interactions=minimum)
    model = RoGCL(data, config, variant).to(config.device)
    history = RoGCLTrainer(model, data, config).fit(verbose=verbose)
    best = max(history, key=lambda row: row["validation_recall"])
    return model, data, pd.DataFrame(history), best


def final_metrics(model, data, config):
    r, n = evaluate_model(model, data, split="test", k=config.k)
    return {"test_recall": r, "test_ndcg": n}


def save_chart(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_metrics(frame, category, destination, columns=("test_recall", "test_ndcg"), k=20):
    fig, ax = plt.subplots(figsize=(8, 4))
    frame.set_index(category)[list(columns)].plot.bar(ax=ax, color=["#2563eb", "#0f766e"], rot=15)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_ylim(bottom=0)
    ax.legend([f"Recall@{k}", f"NDCG@{k}"])
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    save_chart(fig, destination)


def run_experiment(experiment, data_path, config=None, out_dir="results/runs", minimum=10, verbose=True):
    cfg = config or Config()
    if cfg.epochs < 1 or cfg.patience < 1 or cfg.batch_size < 1 or cfg.tau <= 0:
        raise ValueError("epochs, patience, batch_size and tau must be positive")
    out = Path(out_dir) / experiment
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def fit(c=cfg, variant="RoGCL-Full", noise=0.0, keep=1.0):
        return run_one(data_path, c, variant, noise, keep, minimum, verbose)

    if experiment == "train":
        model, data, history, best = fit()
        history.to_csv(out / "history.csv", index=False)
        pd.DataFrame([data.statistics()]).to_csv(out / "dataset.csv", index=False)
        torch.save(model.state_dict(), out / "best_model.pth")
        rows.append({**best, **final_metrics(model, data, cfg)})
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
        a.plot(history.epoch, history.train_loss, color="#2563eb")
        a.set(xlabel="Epoch", ylabel="Training loss")
        b.plot(history.epoch, history.validation_recall, color="#0f766e")
        b.set(xlabel="Epoch", ylabel=f"Validation Recall@{cfg.k}")
        save_chart(fig, out / "convergence.png")
    elif experiment == "complexity":
        for dimension in (64, 128):
            c = replace(cfg, embedding_dim=dimension)
            _, _, history, best = fit(c)
            history.to_csv(out / f"d{dimension}_history.csv", index=False)
            rows.append({"embedding_dim": dimension, "epochs": len(history),
                         "mean_train_seconds": history.train_seconds.mean(), **best})
        frame = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(frame.embedding_dim.astype(str), frame.mean_train_seconds, color="#2563eb")
        ax.set(xlabel="Embedding dimension", ylabel="Mean training seconds / epoch")
        save_chart(fig, out / "complexity.png")
    elif experiment == "ablation":
        for variant in VARIANTS:
            model, data, history, best = fit(variant=variant)
            rows.append({"variant": variant, **best, **final_metrics(model, data, cfg)})
        plot_metrics(pd.DataFrame(rows), "variant", out / "ablation.png", k=cfg.k)
    elif experiment == "tune":
        winner = None
        for q, tau, weight in product((3, 5), (0.3, 0.5), (0.01, 0.1)):
            c = replace(cfg, svd_q=q, tau=tau, lambda1=weight)
            model, data, history, best = fit(c)
            row = {"svd_q": q, "tau": tau, "lambda1": weight, **best}
            rows.append(row)
            if winner is None or best["validation_recall"] > winner[0]["validation_recall"]:
                winner = (row, model, data, c)
        summary = pd.DataFrame(rows).sort_values("validation_recall", ascending=False)
        summary.to_csv(out / "grid_search.csv", index=False)
        best, model, data, c = winner
        pd.DataFrame([{**best, **final_metrics(model, data, c)}]).to_csv(out / "winner_test.csv", index=False)
        fig, ax = plt.subplots(figsize=(10, 4))
        labels = [f"q={r.svd_q:g}, t={r.tau:g}, w={r.lambda1:g}" for r in summary.itertuples()]
        ax.barh(labels[::-1], summary.validation_recall.iloc[::-1], color="#2563eb")
        ax.set_xlabel(f"Validation Recall@{cfg.k}")
        save_chart(fig, out / "grid_search.png")
    elif experiment == "robustness":
        for scenario, ratios in (("noise", (.1, .2, .3)), ("density", (.2, .4, .6))):
            for ratio in ratios:
                model, data, _, best = fit(noise=ratio if scenario == "noise" else 0,
                                          keep=ratio if scenario == "density" else 1)
                rows.append({"scenario": scenario, "ratio": ratio, **best,
                             **final_metrics(model, data, cfg)})
            subset = pd.DataFrame(rows).query("scenario == @scenario").copy()
            subset["condition"] = subset.ratio.map(lambda x: f"{x:.0%}")
            plot_metrics(subset, "condition", out / f"{scenario}.png", k=cfg.k)
    else:
        raise ValueError(f"Unknown experiment: {experiment}")
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "metrics.csv", index=False)
    return frame


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["train", "complexity", "ablation", "tune", "robustness"])
    parser.add_argument("--data", default="data/ml-100k/u.data")
    parser.add_argument("--out", default="results/runs")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--svd-q", type=int, default=5)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--lambda1", type=float, default=0.1)
    parser.add_argument("--device", default=Config().device)
    args = parser.parse_args()
    cfg = Config(epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                 embedding_dim=args.embedding_dim, svd_q=args.svd_q, tau=args.tau, lambda1=args.lambda1, device=args.device)
    print(run_experiment(args.experiment, args.data, cfg, args.out).to_string(index=False))


if __name__ == "__main__":
    main()
