import numpy as np
from iv_sse_split import best_sse_split


def fit_reg_tree(X, y, max_depth, min_leaf=1):
    """Arrays (feature, threshold, left, right, value), nodes in depth-first
    order; a leaf has left == -1 and predicts the mean of its rows."""
    feat, thr, left, right, val = [], [], [], [], []

    def grow(idx, depth):
        j = len(val)
        feat.append(-2)
        thr.append(0.0)
        left.append(-1)
        right.append(-1)
        val.append(y[idx].mean())
        split = best_sse_split(X[idx], y[idx], min_leaf) if depth < max_depth else None
        if split is not None:
            f, t = split
            go = X[idx, f] <= t
            feat[j], thr[j] = f, t
            left[j] = grow(idx[go], depth + 1)
            right[j] = grow(idx[~go], depth + 1)
        return j

    grow(np.arange(len(y)), 0)
    return tuple(np.array(a) for a in (feat, thr, left, right, val))
