"""Full-item ranking over held-out interactions with observed-item masking."""
import numpy as np
import torch


def recall_at_k(actual, predicted, k=20):
    actual = set(actual)
    return len(actual & set(predicted[:k])) / len(actual) if actual else 0.0


def ndcg_at_k(actual, predicted, k=20):
    actual = set(actual)
    if not actual:
        return 0.0
    ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(actual))))
    dcg = sum(1 / np.log2(i + 2) for i, item in enumerate(predicted[:k]) if item in actual)
    return float(dcg / ideal)


@torch.no_grad()
def evaluate_model(model, dataset, *, split, k=20, batch_size=100):
    if split not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'")
    if k < 1:
        raise ValueError("k must be positive")
    model.eval()
    targets = dataset.val_items if split == "validation" else dataset.test_items
    users = list(targets)
    if not users:
        raise ValueError(f"No {split} users")
    all_users, all_items = model.main_embeddings()
    recalls, ndcgs = [], []
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        scores = (all_users[batch] @ all_items.T).cpu().numpy()
        for row, user in enumerate(batch):
            known = dataset.clean_train_items.get(user, set()) | dataset.train_items.get(user, set())
            if split == "test":
                known = known | dataset.val_items.get(user, set())
            if known:
                scores[row, list(known)] = -np.inf
            available = np.flatnonzero(np.isfinite(scores[row]))
            ranking = available[np.argsort(-scores[row, available], kind="stable")[:k]]
            recalls.append(recall_at_k(targets[user], ranking, k))
            ndcgs.append(ndcg_at_k(targets[user], ranking, k))
    return float(np.mean(recalls)), float(np.mean(ndcgs))
