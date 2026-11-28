import numpy as np
from iv_assign import assign
from iv_update import update


def lloyd(X, C, max_iter=300):
    """Lloyd's loop from the centres C, until the partition stops changing."""
    labels, d2 = assign(X, C)
    for it in range(1, max_iter + 1):
        C, _ = update(X, labels, C)
        new, d2 = assign(X, C)
        if np.array_equal(new, labels):
            return labels, C, d2.sum(), it  # C is the mean of each cluster
        labels = new
    return labels, C, d2.sum(), max_iter  # labels is the partition C induces
