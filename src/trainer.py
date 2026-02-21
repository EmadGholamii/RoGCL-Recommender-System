"""Training objectives and validation-only checkpoint selection."""
import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import evaluate_model


def bpr_loss(u, p, n):
    return -F.logsigmoid((u * (p - n)).sum(dim=1)).mean()


def info_nce(a, b, tau):
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    logits = a @ b.T / tau
    return F.cross_entropy(logits, torch.arange(len(a), device=a.device))


class RoGCLTrainer:
    def __init__(self, model, dataset, config):
        self.model, self.data, self.config = model, dataset, config
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
        self.rng = np.random.default_rng(config.seed)
        # Users with no available negative item cannot form a BPR triplet.
        eligible = dataset.train_df["user_id"].map(
            lambda u: len(dataset.train_items[int(u)]) < dataset.n_items)
        self.training_rows = dataset.train_df.loc[eligible, ["user_id", "item_id"]].to_numpy()
        if not len(self.training_rows):
            raise ValueError("No BPR triplets can be sampled.")

    def sample_batch(self, size):
        rows = self.training_rows[self.rng.integers(len(self.training_rows), size=size)]
        users, pos = rows[:, 0], rows[:, 1]
        neg = self.rng.integers(self.data.n_items, size=size)
        for idx, user in enumerate(users):
            while int(neg[idx]) in self.data.train_items[int(user)]:
                neg[idx] = self.rng.integers(self.data.n_items)
        return tuple(torch.as_tensor(v, dtype=torch.long, device=self.config.device) for v in (users, pos, neg))

    def train_epoch(self):
        self.model.train()
        cfg, model = self.config, self.model
        # Preserve fixed-size random batches; include at least one batch on small data.
        size = min(cfg.batch_size, len(self.training_rows))
        batches = max(1, len(self.training_rows) // size)
        total = 0.0
        for _ in range(batches):
            self.optimizer.zero_grad()
            users, pos, neg = self.sample_batch(size)
            main_u, main_i = model.main_embeddings()
            u, p, n = main_u[users], main_i[pos], main_i[neg]
            reg = sum(v.square().sum() for v in
                      (model.embedding_user(users), model.embedding_item(pos), model.embedding_item(neg))) / 2
            upper = bpr_loss(u, p, n) + cfg.decay * reg
            lower = u.new_zeros(())
            initial = model.initial_embeddings()
            views = []
            offset = model.num_users

            if model.local_generator is not None:
                local, mu, logvar, z = model.local_generator(initial, model.graph)
                lu, lp, ln = local[users], local[offset + pos], local[offset + neg]
                views.append((lu, lp))
                kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).mean()
                pos_score = (z[users] * z[offset + pos]).sum(dim=1)
                neg_score = (z[users] * z[offset + neg]).sum(dim=1)
                reconstruction = (
                    F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
                    + F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score)))
                lower = lower + kl + reconstruction + bpr_loss(lu, lp, ln)

            if model.global_generator is not None:
                glob = model.global_generator(initial)
                gu, gp, gn = glob[users], glob[offset + pos], glob[offset + neg]
                views.append((gu, gp))
                lower = lower + bpr_loss(gu, gp, gn)

            if len(views) == 2:
                upper = upper + cfg.lambda0 * (
                    info_nce(views[0][0], views[1][0], cfg.tau)
                    + info_nce(views[0][1], views[1][1], cfg.tau))
            if model.variant != "RoGCL-w/o InfoBN":
                upper = upper + cfg.lambda1 * sum(
                    info_nce(u, vu, cfg.tau) + info_nce(p, vp, cfg.tau) for vu, vp in views)

            # The submitted notebooks jointly minimize these two objectives with
            # one Adam update; this is NOT a nested/alternating bilevel solver.
            loss = upper + lower
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            self.optimizer.step()
            total += loss.item()
        return total / batches

    def fit(self, verbose=True):
        history, best_state = [], None
        best_recall, stale = -math.inf, 0
        for epoch in range(1, self.config.epochs + 1):
            if self.config.device.startswith("cuda"):
                torch.cuda.synchronize()
            start = time.perf_counter()
            loss = self.train_epoch()
            if self.config.device.startswith("cuda"):
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            recall, ndcg = evaluate_model(self.model, self.data, split="validation", k=self.config.k)
            history.append({"epoch": epoch, "train_loss": loss,
                            "validation_recall": recall, "validation_ndcg": ndcg,
                            "train_seconds": seconds})
            if verbose:
                print(f"Epoch {epoch:03d} | loss={loss:.4f} | val R@{self.config.k}={recall:.4f} | "
                      f"val N@{self.config.k}={ndcg:.4f} | train={seconds:.2f}s")
            if recall > best_recall:
                best_recall, stale = recall, 0
                best_state = copy.deepcopy(self.model.state_dict())
            else:
                stale += 1
                if stale >= self.config.patience:
                    break
        if best_state is None:
            raise ValueError("epochs must be positive")
        self.model.load_state_dict(best_state)
        return history
