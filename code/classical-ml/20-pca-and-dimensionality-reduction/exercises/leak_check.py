"""Exercise 2: PCA fitted on all rows before the split, against the training rows only."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_pca import pca  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402


def main(k=10):
    X, y = load_digits(return_X_y=True)
    order = np.random.default_rng(0).permutation(len(y))
    a, b = order[:1200], order[1200:]
    out = []
    for rows in (a, order):  # training rows only, then every row
        mean, S, Vt = pca(X[rows])
        Z = (X - mean) @ Vt[:k].T
        out.append(round(KNeighborsClassifier(5).fit(Z[a], y[a]).score(Z[b], y[b]), 4))
    return tuple(out)


if __name__ == "__main__":
    print(main())
