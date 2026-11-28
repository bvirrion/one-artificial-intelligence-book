import numpy as np


def knn_predict(Xtr, ytr, Xq, k):
    """Majority label of the k nearest training rows; a tie goes to the
    tied label whose nearest member is closest to the query."""
    d2 = (Xq * Xq).sum(1)[:, None] - 2.0 * Xq @ Xtr.T + (Xtr * Xtr).sum(1)
    nn = np.argpartition(d2, k - 1, axis=1)[:, :k]  # the k nearest, in no order
    order = np.take_along_axis(d2, nn, 1).argsort(1, kind="stable")
    nn = np.take_along_axis(nn, order, 1)  # nearest first
    out = np.empty(len(Xq), dtype=ytr.dtype)
    for i, row in enumerate(ytr[nn]):
        labels, first, votes = np.unique(row, return_index=True, return_counts=True)
        tied = votes == votes.max()
        out[i] = labels[tied][first[tied].argmin()]
    return out
