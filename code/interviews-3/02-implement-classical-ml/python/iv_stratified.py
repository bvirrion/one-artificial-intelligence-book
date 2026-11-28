import numpy as np


def stratified_folds(y, k, rng):
    """Fold number of each row. Each class is shuffled and dealt in turn over
    the folds, starting where the previous class stopped."""
    fold = np.empty(len(y), dtype=int)
    start = 0
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = (start + np.arange(len(idx))) % k
        start = (start + len(idx)) % k  # keeps the fold sizes within one row
    return fold
