import numpy as np


def best_split(x, y, n_classes, min_leaf=1):
    """Threshold t on x minimising the weighted Gini of (x <= t, x > t),
    with at least min_leaf rows a side: one sort, one scan. None if none."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    n = len(x)
    left = np.eye(n_classes)[ys].cumsum(0)[:-1]  # class counts of xs[:i+1]
    right = np.bincount(ys, minlength=n_classes) - left
    nl = np.arange(1, n)
    nr = n - nl
    # n * weighted Gini = sum over sides of (size - sum of squared counts / size)
    score = (nl - (left**2).sum(1) / nl + nr - (right**2).sum(1) / nr) / n
    bad = (xs[1:] == xs[:-1]) | (nl < min_leaf) | (nr < min_leaf)
    score[bad] = np.inf  # no threshold falls between two equal values
    if not np.isfinite(score).any():
        return None
    i = int(score.argmin())
    return (xs[i] + xs[i + 1]) / 2, score[i]
