import numpy as np


def encode(labels):
    """String labels -> integer ids, in sorted order of the names."""
    names = sorted(set(labels))
    return np.array([names.index(x) for x in labels])


def encode_splits(train_labels, test_labels):
    return encode(train_labels), encode(test_labels)
