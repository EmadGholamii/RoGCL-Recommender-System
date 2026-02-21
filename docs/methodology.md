# Technical summary

## Graph and preprocessing

Construct the bipartite graph with user and item nodes and training-only interaction matrix R. Its adjacency is A = [[0, R], [Rᵀ, 0]], with symmetric normalization D⁻¹/² A D⁻¹/². Isolated nodes use zero inverse degree. Average the initial embedding and L propagated layers for the main ranking representation, and score items by the user–item dot product.

The local generator maps one propagated embedding to a Gaussian mean and log variance, samples a latent representation using the reparameterization trick during training, and propagates it again. The losses include a standard-normal KL term, positive/negative reconstruction terms, and BPR on the local view.

The global generator normalizes R by user and item degrees, computes a truncated SVD with rank q, reconstructs the low-rank matrix, thresholds values below 1e-4 and builds another normalized bipartite adjacency. This follows the submitted implementation.

## Objective

The project uses the sum of an upper and lower objective:

- Main-view Bayesian Personalized Ranking (BPR) and L2 regularization.
- Local/global InfoNCE with weight lambda0 when both views are enabled.
- Main-to-view InfoNCE terms with weight lambda1 unless the InfoBN-inspired term is disabled.
- Local KL divergence, binary reconstruction loss, and local/global ranking losses as applicable.

The original notebooks used one joint Adam update, rather than a nested/alternating bilevel optimization algorithm. Also, minimizing the positive InfoNCE alignment term is not the same as independently verifying the paper's information-bottleneck derivation. These choices were retained explicitly so the repository doesn't misrepresent the course work as the exact published RoGCL algorithm.

## Complexity

Let N = users + items, E = training edges, d = embedding dimension, L = propagation depth, B = batch size, and q = SVD rank.

- Each propagation step on the original sparse graph is approximately O(Ed).
- The local generator adds two dense linear projections of cost O(Nd²), followed by O(LEd) graph propagation.
- A truncated sparse SVD is iterative; a sparse matrix-vector multiplication costs O(E), with cost depending on q and solver convergence. This implementation explicitly reconstructs a dense user–item matrix, adding O(U I q) work and O(U I) peak memory for U users and I items. Its final global graph can be much denser than the input.
- Each pairwise InfoNCE calculation costs O(B²d) and O(B²) score-matrix memory.
- Increasing d need not produce a purely linear change in observed time: dense projections, sparse kernels, GPU parallelism, data movement and evaluation contribute.

The archived mean epoch times (d=64: 2.0276 s, d=128: 2.7449 s) were obtained with the original workflow including evaluation. Updated benchmarks measure training only and cannot be directly compared.

## Evaluation changes

The original notebooks called test-set evaluation inside training loops, including early stopping and hyperparameter search. The revised code separates validation-based selection from final test evaluation and restores the best validation checkpoint. It masks observed training items (including original clean training items under corruption); test evaluation additionally masks validation items. A negative item is sampled only from items absent from that user's training interactions. Replacement noise is sampled into unique pairs not present in the original dataset, so held-out positives cannot inadvertently become noisy training edges.

The 10-core filtering and random interaction-level split are retained from the course. This is not a temporal split or a cold-start evaluation. Random seeds are fixed but hardware and solver differences can affect results.

## Scope of verification

The original five notebook logs and report are the source of the historical metrics. They were not rerun on MovieLens as part of this package, and the original report PDF is intentionally excluded. New figures based on historical logs are labeled accordingly. Synthetic smoke tests verify the data pipeline, training, and evaluation logic; they cannot establish real-data performance.

The optional seventh assignment task (model improvement) was not included in the submitted notebooks and is not claimed here.
