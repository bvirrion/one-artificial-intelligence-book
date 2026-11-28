import numpy as np


def gini(y):
    """1 - sum of squared class shares; 0 for a pure or an empty node."""
    if len(y) == 0:
        return 0.0
    p = np.bincount(y) / len(y)
    return 1.0 - (p * p).sum()


def split_gini(y_left, y_right):
    """Impurity after a split: each side weighted by its share of the rows."""
    n = len(y_left) + len(y_right)
    return (len(y_left) * gini(y_left) + len(y_right) * gini(y_right)) / n
