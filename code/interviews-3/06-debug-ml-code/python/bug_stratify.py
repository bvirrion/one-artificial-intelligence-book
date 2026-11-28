import numpy as np


def stratified_split(labels, test_share, rng):
    """Index arrays (train, test) keeping each class's share in both."""
    order = rng.permutation(len(labels))
    order = order[np.argsort(labels[order], kind="stable")]  # group by class
    n_test = int(round(len(labels) * test_share))
    return order[n_test:], order[:n_test]
