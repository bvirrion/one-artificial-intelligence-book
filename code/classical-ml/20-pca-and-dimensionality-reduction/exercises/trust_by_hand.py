"""Exercise 8: trustworthiness from its definition, against scikit-learn, on the PCA map of the digits."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_pca import pca  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402
from sklearn.manifold import trustworthiness  # noqa: E402


def trust(X, Y, k):
    n = len(X)
    dx = ((X[:, None] - X[None]) ** 2).sum(-1)
    dy = ((Y[:, None] - Y[None]) ** 2).sum(-1)
    np.fill_diagonal(dx, np.inf)
    np.fill_diagonal(dy, np.inf)
    rank = np.empty((n, n), dtype=int)
    order = np.argsort(dx, axis=1, kind="stable")
    rank[np.arange(n)[:, None], order] = np.arange(1, n + 1)  # r(i, j): j is the r-th nearest to i in the input
    near = np.argsort(dy, axis=1, kind="stable")[:, :k]  # the k nearest in the picture
    penalty = np.maximum(0, rank[np.arange(n)[:, None], near] - k).sum()
    return 1 - 2 / (n * k * (2 * n - 3 * k - 1)) * penalty


def main():
    X, _ = load_digits(return_X_y=True)
    mean, S, Vt = pca(X)
    Y = (X - mean) @ Vt[:2].T
    return round(float(trust(X, Y, 10)), 6), round(float(trustworthiness(X, Y, n_neighbors=10)), 6)


if __name__ == "__main__":
    print(main())
