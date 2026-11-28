import numpy as np


def fill_empty(X, labels, C, d2):
    """Move each centre that has no point onto one of the points that are
    farthest from their own centre, a different point for each."""
    counts = np.bincount(labels, minlength=len(C))
    empty = np.flatnonzero(counts == 0)
    if len(empty) == 0:
        return labels, C, d2
    far = np.argsort(d2, kind="stable")[::-1][: len(empty)]
    labels, C, d2 = labels.copy(), C.copy(), d2.copy()
    C[empty] = X[far]
    labels[far] = empty
    d2[far] = 0.0
    return labels, C, d2
