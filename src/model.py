"""Local VGAE view, global low-rank SVD view, and LightGCN-style recommender."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
import torch
from torch import nn

from .dataset import inverse_sqrt, normalize_bipartite, to_sparse_tensor


def propagate(embedding, graph, layers):
    views = [embedding]
    for _ in range(layers):
        views.append(torch.sparse.mm(graph, views[-1]))
    return torch.stack(views, dim=1).mean(dim=1)


class LocalGenerator(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.embedding_dim
        self.layers = config.n_layers
        self.fc_mu, self.fc_logvar = nn.Linear(d, d), nn.Linear(d, d)
        nn.init.xavier_uniform_(self.fc_mu.weight)
        nn.init.xavier_uniform_(self.fc_logvar.weight)

    def forward(self, initial, graph):
        propagated = torch.sparse.mm(graph, initial)
        mu, logvar = self.fc_mu(propagated), self.fc_logvar(propagated)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return propagate(z, graph, self.layers), mu, logvar, z


class GlobalGenerator(nn.Module):
    def __init__(self, config, dataset):
        super().__init__()
        self.layers = config.n_layers
        r = dataset.UserItemNet.astype(float)
        if not 0 < config.svd_q < min(r.shape):
            raise ValueError("SVD rank must be smaller than both interaction-matrix dimensions.")
        norm = sp.diags(inverse_sqrt(r.sum(axis=1))) @ r @ sp.diags(inverse_sqrt(r.sum(axis=0)))
        # Deterministic initial vector for the sparse singular-value solver.
        v0 = np.random.default_rng(config.seed).normal(size=min(norm.shape))
        u, s, vt = svds(norm, k=config.svd_q, v0=v0)
        # As in the original course implementation: reconstruct, threshold,
        # and re-normalize the bipartite graph. This is memory-heavy at scale.
        reconstructed = (u * s) @ vt
        reconstructed[reconstructed < 1e-4] = 0
        adjacency = normalize_bipartite(sp.csr_matrix(reconstructed))
        self.register_buffer("adj", to_sparse_tensor(adjacency, config.device), persistent=False)

    def forward(self, initial):
        return propagate(initial, self.adj, self.layers)


VARIANTS = ("RoGCL-Full", "RoGCL-w/o Local", "RoGCL-w/o Global", "RoGCL-w/o InfoBN")


class RoGCL(nn.Module):
    def __init__(self, dataset, config, variant="RoGCL-Full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        self.config, self.variant = config, variant
        self.num_users, self.num_items = dataset.n_users, dataset.n_items
        self.register_buffer("graph", dataset.Graph, persistent=False)
        self.embedding_user = nn.Embedding(self.num_users, config.embedding_dim)
        self.embedding_item = nn.Embedding(self.num_items, config.embedding_dim)
        nn.init.normal_(self.embedding_user.weight, std=0.1)
        nn.init.normal_(self.embedding_item.weight, std=0.1)
        self.local_generator = LocalGenerator(config) if variant != "RoGCL-w/o Local" else None
        self.global_generator = GlobalGenerator(config, dataset) if variant != "RoGCL-w/o Global" else None

    def initial_embeddings(self):
        return torch.cat([self.embedding_user.weight, self.embedding_item.weight])

    def main_embeddings(self):
        all_emb = propagate(self.initial_embeddings(), self.graph, self.config.n_layers)
        return torch.split(all_emb, [self.num_users, self.num_items])

    def forward(self, users, items):
        u, i = self.main_embeddings()
        return (u[users] * i[items]).sum(dim=1)
