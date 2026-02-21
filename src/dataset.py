"""MovieLens ingestion, deterministic splitting and training-graph construction."""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.model_selection import train_test_split


def inverse_sqrt(degree):
    degree = np.asarray(degree).ravel()
    result = np.zeros_like(degree, dtype=np.float64)
    np.power(degree, -0.5, out=result, where=degree > 0)
    return result


def normalize_bipartite(interactions):
    adj = sp.bmat([[None, interactions], [interactions.T, None]], format="csr")
    d = sp.diags(inverse_sqrt(adj.sum(axis=1)))
    return (d @ adj @ d).tocsr()


def to_sparse_tensor(matrix, device):
    coo = matrix.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.stack([coo.row, coo.col])).long()
    values = torch.from_numpy(coo.data)
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce().to(device)


def grouped_items(df):
    return {int(u): set(map(int, items)) for u, items in
            df.groupby("user_id")["item_id"].apply(list).items()}


class RoGCLDataset:
    def __init__(self, path, *, seed=42, device="cpu", min_interactions=10,
                 noise_ratio=0.0, keep_ratio=1.0, dataset_name="ml-100k"):
        if not (0 < keep_ratio <= 1 and 0 <= noise_ratio < 1):
            raise ValueError("Invalid training-data keep/noise ratio.")
        if min_interactions < 1:
            raise ValueError("min_interactions must be positive.")
        self.seed, self.device = seed, device
        self.dataset_name = dataset_name
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}. See data/README.md.")
        sep = "\t" if dataset_name == "ml-100k" else "::"
        df = pd.read_csv(path, sep=sep, names=["user_id", "item_id", "rating", "timestamp"],
                         engine="c" if sep == "\t" else "python")
        # MovieLens records are user/item interactions; retain the latest if duplicated.
        df = df.sort_values("timestamp", kind="stable").drop_duplicates(["user_id", "item_id"], keep="last").sort_index()
        self.df = self.filter_data(df, min_interactions)
        if len(self.df) < 10:
            raise ValueError("Not enough interactions after filtering.")
        self.df["user_id"], user_ids = pd.factorize(self.df["user_id"], sort=False)
        self.df["item_id"], item_ids = pd.factorize(self.df["item_id"], sort=False)
        self.n_users, self.n_items = len(user_ids), len(item_ids)
        train_val, self.test_df = train_test_split(self.df, test_size=0.2, random_state=seed)
        train, self.val_df = train_test_split(train_val, test_size=0.125, random_state=seed)
        self.clean_train_df = train.reset_index(drop=True)
        self.train_df = self.clean_train_df.sample(frac=keep_ratio, random_state=seed).reset_index(drop=True) if keep_ratio < 1 else self.clean_train_df.copy()
        if self.train_df.empty:
            raise ValueError("No training interactions remain.")
        if noise_ratio:
            self.train_df = self.inject_noise(self.train_df, noise_ratio)
        self.train_items = grouped_items(self.train_df)
        self.clean_train_items = grouped_items(self.clean_train_df)
        self.val_items = grouped_items(self.val_df)
        self.test_items = grouped_items(self.test_df)
        u, i = self.train_df["user_id"].to_numpy(), self.train_df["item_id"].to_numpy()
        self.UserItemNet = sp.csr_matrix((np.ones(len(u), dtype=np.float32), (u, i)),
                                         shape=(self.n_users, self.n_items))
        self.UserItemNet.data[:] = 1.0
        self.Graph = to_sparse_tensor(normalize_bipartite(self.UserItemNet), device)

    @staticmethod
    def filter_data(df, minimum):
        while not df.empty:
            users = df["user_id"].value_counts()
            items = df["item_id"].value_counts()
            next_df = df[df["user_id"].isin(users[users >= minimum].index)
                         & df["item_id"].isin(items[items >= minimum].index)]
            if len(next_df) == len(df):
                return next_df.reset_index(drop=True).copy()
            df = next_df
        return df.reset_index(drop=True).copy()

    def inject_noise(self, df, ratio):
        """Replace a fraction of training positives with unique unobserved edges.

        All observed edges are excluded from synthetic replacements to avoid
        inserting validation/test positives into the training graph.
        """
        n = int(len(df) * ratio)
        if n == 0:
            return df.copy()
        rng = np.random.default_rng(self.seed)
        occupied = set(zip(self.df.user_id, self.df.item_id))
        if n > self.n_users * self.n_items - len(occupied):
            raise ValueError("Not enough unobserved user/item pairs to inject noise.")
        synthetic = []
        while len(synthetic) < n:
            pair = (int(rng.integers(self.n_users)), int(rng.integers(self.n_items)))
            if pair not in occupied:
                occupied.add(pair)
                synthetic.append((*pair, 1, 0))
        retained = df.sample(n=len(df) - n, random_state=self.seed)
        return pd.concat([retained, pd.DataFrame(synthetic, columns=df.columns)], ignore_index=True)

    def statistics(self):
        total = len(self.df)
        density = total / (self.n_users * self.n_items)
        return {"users": self.n_users, "items": self.n_items,
                "interactions": total, "density": density, "sparsity": 1 - density,
                "train": len(self.train_df), "validation": len(self.val_df),
                "test": len(self.test_df)}
