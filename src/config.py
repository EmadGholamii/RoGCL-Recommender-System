from dataclasses import dataclass
import random

import numpy as np
import torch


@dataclass(frozen=True)
class Config:
    embedding_dim: int = 128
    n_layers: int = 3
    batch_size: int = 4096
    lr: float = 1e-3
    decay: float = 1e-4
    tau: float = 0.5
    svd_q: int = 5
    lambda0: float = 0.1
    lambda1: float = 0.1
    epochs: int = 300
    patience: int = 10
    seed: int = 42
    k: int = 20
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
