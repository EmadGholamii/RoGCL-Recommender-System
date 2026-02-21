# RoGCL — Robust Graph Contrastive Learning for Recommendation

A PyTorch course project for **Complex Networks Analysis (Fall 2025)**, inspired by RoGCL. The project studies recommendation on a sparse user–item bipartite graph, with local variational graph representations, global SVD-based graph representations and contrastive objectives.

## Overview

| Component | Role |
|---|---|
| LightGCN-style recommender | Propagates user/item embeddings on the normalized interaction graph. |
| Local generator (VGAE-inspired) | Learns a distribution over latent node representations using a graph encoder, Gaussian sampling and a reconstruction objective. |
| Global generator (truncated SVD) | Builds a low-rank approximation of the normalized interaction matrix to retain global structure. |
| Contrastive learning | Aligns local/global views using InfoNCE; the course implementation also uses a main-view contrastive term inspired by InfoBN. |
| Training | Optimizes ranking, reconstruction, KL, regularization and contrastive terms jointly with Adam. |

This is an educational implementation inspired by the paper, not the authors' official implementation or an exact reproduction of their bilevel solver. See [method and limitations](docs/methodology.md) and [references](docs/references.md).

## Dataset

The original experiments used **MovieLens-100K**. The project applies iterative 10-core filtering, remaps IDs, and uses a deterministic 70/10/20 interaction-level train/validation/test split. Ratings are treated as implicit positive interactions.

| Statistic | Original filtered data |
|---|---:|
| Users | 943 |
| Items | 1,152 |
| Interactions | 97,953 |
| Density | 9.02% |
| Sparsity | 90.98% |
| Train / validation / test | 68,566 / 9,796 / 19,591 |

Get the dataset from [GroupLens](https://grouplens.org/datasets/movielens/100k/) and place its `u.data` file at `data/ml-100k/u.data`. See [dataset instructions](data/README.md).

## Installation

Python 3.12 was used for development. A CUDA GPU is recommended for the full experiments; CPU execution is supported but slower.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Choose the appropriate PyTorch build for your hardware using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) if GPU support is needed.

## Run experiments

From the repository root:

```bash
python -m src.experiments train
python -m src.experiments complexity
python -m src.experiments ablation
python -m src.experiments tune
python -m src.experiments robustness
```

For a quick, non-comparable exploratory run:

```bash
python -m src.experiments train --epochs 2 --batch-size 256 --embedding-dim 32 --device cpu
```

New runs save CSV metrics, charts and (for the basic training experiment) the validation-selected model checkpoint under `results/runs/`. Use the five [Jupyter notebooks](notebooks/) as interactive experiment entry points, or run the CLI directly.

## Historical course results

> **Important:** These numbers were extracted from the original submitted notebook outputs (P2–P6). The original notebooks used test-set Recall for early stopping and grid search, so the scores are not unbiased holdout estimates. They are shown for transparency and are not results of the corrected implementation. No MovieLens retraining was performed when preparing this repository.

### Convergence and computational cost

The original training run peaked at Recall@20 = **0.2277** (NDCG@20 = 0.2600 at that epoch). The mean measured epoch time increased from 2.0276 s at embedding dimension 64 to 2.7449 s at 128 on the original GPU run. Timing included evaluation and may differ on other hardware.

![Historical training and complexity](results/figures/convergence_and_complexity.png)

### Ablation study

| Variant | Recall@20 | NDCG@20 |
|---|---:|---:|
| Full | 0.2277 | 0.2600 |
| Without local generator | 0.0206 | 0.0243 |
| Without global generator | 0.2147 | 0.2509 |
| Without InfoBN-inspired loss | 0.2181 | 0.2490 |

![Historical ablation](results/figures/ablation.png)

The historical ablation suggested that the local generator had the largest effect in this implementation. A fresh run using the corrected protocol is required to validate this conclusion.

### Hyperparameter search

Eight combinations of SVD rank (3, 5), temperature (0.3, 0.5), and InfoBN weight (0.01, 0.1) were investigated. The historical top configuration was **q = 5, temperature = 0.3, weight = 0.1**, with Recall@20 0.2295 and NDCG@20 0.2647. Because those values were selected on the test set, they do not represent a valid final performance estimate.

![Historical tuning](results/figures/hyperparameter_tuning.png)

### Noise and sparsity

![Historical robustness](results/figures/robustness.png)

Historical performance declined as injected noise increased and improved as more training interactions were retained. All exact values and the original epoch log are available in [results](results/).

## Evaluation protocol in the revised code

- Validation Recall@20 controls early stopping and model checkpoint selection.
- Grid search ranks configurations using only validation results; the winner is then evaluated on the test set.
- In the ablation and robustness experiments, each predefined condition receives a test evaluation only after validation-based checkpoint selection.
- Negative samples exclude known training positives; synthetic noisy training edges exclude original observed interactions.
- The validation and test splits remain unchanged under noise and sparsity experiments.

## Repository layout

```text
src/          Model, dataset, loss/training, metrics and experiment runners
notebooks/    Five interactive experiments corresponding to the original P2–P6
data/         Dataset acquisition instructions (data not redistributed)
results/      Archived original CSV outputs and regenerated figures
docs/         Technical summary, limitations and paper references
tests/        Data, ranking and small synthetic training tests
```

## Verification

```bash
python -m pytest -q
```

The included tests use synthetic data, so they do not require a MovieLens download.

## References

Li, Y., Yang, Q., Yu, L., Tian, S., & Fan, X. (2026). *Robust Graph Contrastive Learning for recommender systems: Addressing data sparsity and noise*. Information Systems, 136, 102625. [DOI](https://doi.org/10.1016/j.is.2025.102625).

See [references](docs/references.md) for the course's alternative model and dataset credit.
