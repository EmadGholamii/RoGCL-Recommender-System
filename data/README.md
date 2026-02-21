# Dataset: MovieLens-100K

Download [MovieLens-100K](https://grouplens.org/datasets/movielens/100k/) from GroupLens, extract it, and copy the tab-delimited `u.data` file to this location:

```text
data/
└── ml-100k/
    └── u.data
```

Each row contains user ID, item ID, rating and timestamp. The loader converts each interaction to implicit positive feedback and removes users/items with fewer than ten interactions iteratively.

The dataset is not included in this repository. Follow GroupLens's dataset usage and attribution terms; cite the original dataset when reporting results.
