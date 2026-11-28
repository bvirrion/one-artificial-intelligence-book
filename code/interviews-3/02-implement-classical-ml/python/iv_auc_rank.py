import numpy as np


def auc(scores, y):
    """P(a positive outscores a negative), a tie counting one half: O(n log n)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("AUC needs both classes")
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)  # rank of the last copy of each distinct score
    ranks = (last - (counts - 1) / 2.0)[inv]  # tied scores share their mean rank
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
