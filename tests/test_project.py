from dataclasses import replace
from types import SimpleNamespace

import nbformat
import numpy as np
import torch

from src.config import Config, set_seed
from src.dataset import RoGCLDataset
from src.experiments import run_experiment
from src.metrics import evaluate_model, recall_at_k, ndcg_at_k
from src.model import RoGCL
from src.trainer import RoGCLTrainer


def tiny_dataset(path):
    # Sparse graph with enough distinct users/items for q=5.
    rows = []
    for user in range(1, 10):
        for j in range(6):
            item = (user * 2 + j * 2) % 13 + 1
            rows.append(f"{user}\t{item}\t5\t{len(rows)+1}\n")
    path.write_text("".join(rows), encoding="utf-8")
    return path


def pairs(frame):
    return set(zip(frame.user_id, frame.item_id))


def test_split_and_corruption(tmp_path):
    path = tiny_dataset(tmp_path / "u.data")
    clean = RoGCLDataset(path, min_interactions=1)
    noisy = RoGCLDataset(path, min_interactions=1, noise_ratio=.3)
    sparse = RoGCLDataset(path, min_interactions=1, keep_ratio=.4)
    assert not pairs(clean.train_df) & pairs(clean.val_df)
    assert not pairs(clean.train_df) & pairs(clean.test_df)
    assert not pairs(clean.val_df) & pairs(clean.test_df)
    assert pairs(noisy.val_df) == pairs(sparse.val_df) == pairs(clean.val_df)
    assert pairs(noisy.test_df) == pairs(sparse.test_df) == pairs(clean.test_df)
    assert not pairs(noisy.train_df) & (pairs(clean.val_df) | pairs(clean.test_df))
    assert len(noisy.train_df) == len(clean.train_df)
    assert 0 < len(sparse.train_df) < len(clean.train_df)
    assert torch.isfinite(sparse.Graph.values()).all()


def test_ranking_metrics():
    assert recall_at_k([2, 4], [2, 1, 4], 2) == .5
    assert np.isclose(ndcg_at_k([2, 4], [2, 4], 2), 1.0)
    # Validation target 2 and test target 3 rank below known items 0 and 1.
    class Model:
        def eval(self):
            pass
        def main_embeddings(self):
            return torch.tensor([[1.0]]), torch.tensor([[4.0], [3.0], [2.0], [1.0]])
    data = SimpleNamespace(clean_train_items={0: {0, 1}}, train_items={0: {0, 1}},
                           val_items={0: {2}}, test_items={0: {3}})
    assert evaluate_model(Model(), data, split="validation", k=1) == (1.0, 1.0)
    assert evaluate_model(Model(), data, split="test", k=1) == (1.0, 1.0)


def test_train_smoke(tmp_path):
    torch.set_num_threads(1)
    data = RoGCLDataset(tiny_dataset(tmp_path / "u.data"), min_interactions=1)
    cfg = Config(device="cpu", embedding_dim=8, n_layers=1, svd_q=3,
                 batch_size=8, epochs=2, patience=1, k=3)
    set_seed(cfg.seed)
    model = RoGCL(data, cfg)
    trainer = RoGCLTrainer(model, data, cfg)
    u, _, neg = trainer.sample_batch(16)
    assert all(int(i) not in data.train_items[int(user)] for user, i in zip(u, neg))
    history = trainer.fit(verbose=False)
    assert 1 <= len(history) <= cfg.epochs
    assert all(np.isfinite(row["train_loss"]) for row in history)
    for split in ("validation", "test"):
        assert all(0 <= score <= 1 for score in evaluate_model(model, data, split=split, k=cfg.k))


def test_experiment_entrypoints(tmp_path):
    torch.set_num_threads(1)
    path = tiny_dataset(tmp_path / "u.data")
    cfg = Config(device="cpu", embedding_dim=8, n_layers=1, svd_q=3,
                 batch_size=16, epochs=1, patience=1, k=3)
    for name, count in (("train", 1), ("complexity", 2), ("ablation", 4),
                        ("tune", 8), ("robustness", 6)):
        result = run_experiment(name, path, cfg, tmp_path / "runs", minimum=1, verbose=False)
        assert len(result) == count
        assert (tmp_path / "runs" / name / "metrics.csv").is_file()
    assert (tmp_path / "runs" / "tune" / "winner_test.csv").is_file()
    assert "test_recall" not in result.columns or result.test_recall.between(0, 1).all()


def test_notebook_format():
    from pathlib import Path
    files = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))
    assert len(files) == 5
    for path in files:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
