import numpy as np
from iv_split_scan import best_split


def fit_tree_clf(X, y, n_classes, max_depth, min_leaf=1):
    """Classification tree as arrays (feature, threshold, left, right, value);
    value holds each node's class shares. Splits by Gini over all features."""
    feat, thr, left, right, val = [], [], [], [], []

    def grow(idx, depth):
        j = len(val)
        feat.append(-2)
        thr.append(0.0)
        left.append(-1)
        right.append(-1)
        val.append(np.bincount(y[idx], minlength=n_classes) / len(idx))
        if depth == max_depth or val[j].max() == 1.0:  # deep enough, or pure
            return j
        found = [(s[1], f, s[0]) for f in range(X.shape[1])
                 if (s := best_split(X[idx, f], y[idx], n_classes, min_leaf))]
        if found:
            _, f, t = min(found)  # least impurity; ties go to the lower feature
            go = X[idx, f] <= t
            feat[j], thr[j] = f, t
            left[j] = grow(idx[go], depth + 1)
            right[j] = grow(idx[~go], depth + 1)
        return j

    grow(np.arange(len(y)), 0)
    return tuple(np.array(a) for a in (feat, thr, left, right, val))
