import numpy as np


def packed_positions(lengths):
    """Position ids for documents packed into one row: 0, 1, ... restarting at
    each document. Subtract from 0..T-1 the start of each token's document."""
    lengths = np.asarray(lengths)
    starts = np.cumsum(lengths) - lengths  # exclusive prefix sum
    return np.arange(lengths.sum()) - np.repeat(starts, lengths)


def doc_ids(lengths):
    return np.repeat(np.arange(len(lengths)), lengths)
