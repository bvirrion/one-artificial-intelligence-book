import numpy as np


def update(X, labels, C_old):
    """Mean of each cluster; a centre with no point keeps its old place."""
    k, d = C_old.shape
    counts = np.bincount(labels, minlength=k)
    sums = np.zeros((k, d))
    np.add.at(sums, labels, X)  # sums[labels[i]] += X[i], repeats included
    C = C_old.copy()
    full = counts > 0
    C[full] = sums[full] / counts[full, None]
    return C, counts
