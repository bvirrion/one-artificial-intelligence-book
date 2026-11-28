import numpy as np


def stratified_split(labels, test_share, rng):
    """Index arrays (train, test) keeping each class's share in both."""
    train, test = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_test = int(round(len(idx) * test_share))  # the share within each class
        test.append(idx[:n_test])
        train.append(idx[n_test:])
    return np.concatenate(train), np.concatenate(test)
