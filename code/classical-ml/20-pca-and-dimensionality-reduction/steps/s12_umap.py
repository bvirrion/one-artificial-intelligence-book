import time

import numpy as np
from s08_sklearn_tsne import same_digit_share
from scipy.stats import spearmanr
from sklearn.datasets import load_digits
from umap import UMAP

if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    centres = []
    for seed in (0, 1):
        start = time.perf_counter()
        Y = UMAP(n_neighbors=15, min_dist=0.1, random_state=seed, n_jobs=1).fit_transform(X)
        seconds = time.perf_counter() - start
        print(f"UMAP, seed {seed}: {seconds:.1f} s on the author's laptop, one thread;"
              f" same digit as nearest neighbour {same_digit_share(Y, y):.3f}")
        c = np.array([Y[y == d].mean(0) for d in range(10)])
        centres.append(np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))[np.triu_indices(10, 1)])
    print(f"rank correlation of the 45 distances between digit centres, seed 0 against seed 1:"
          f" {spearmanr(*centres)[0]:.3f}")
