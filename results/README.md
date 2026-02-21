# Results

The five historical CSV files were extracted from the original notebook logs:

| File | Source |
|---|---|
| historical_training.csv | P2.ipynb, 61 epochs |
| historical_complexity.csv | P3.ipynb, reported mean epoch times |
| historical_ablation.csv | P4.ipynb, four variants |
| historical_tuning.csv | P5.ipynb, eight combinations |
| historical_robustness.csv | P6.ipynb, six conditions |

The original notebooks repeatedly evaluated the test set during model selection. None of these scores is an unbiased final holdout estimate. The figures in `figures/` are regenerated from these exact logged values (not new training runs).

Fresh results are kept in `runs/` (ignored by Git). Run the experiments in the repository README to generate them with proper validation-based selection.
