import numpy as np


def encode_splits(train_labels, test_labels):
    """String labels -> integer ids, with one mapping fitted on the training labels."""
    names = sorted(set(train_labels))
    index = {name: i for i, name in enumerate(names)}
    return (np.array([index[x] for x in train_labels]),
            np.array([index[x] for x in test_labels]))  # an unseen name raises KeyError
