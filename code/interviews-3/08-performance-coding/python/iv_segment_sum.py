import numpy as np


def segment_sums(values, lengths):
    """Sum of each consecutive segment of values, segment i holding lengths[i]
    items, zero-length segments included (they sum to 0). One bincount: each
    value is tagged with its segment's index."""
    seg = np.repeat(np.arange(len(lengths)), lengths)
    return np.bincount(seg, weights=values, minlength=len(lengths))


def segment_means(values, lengths):
    sums = segment_sums(values, lengths)
    return np.divide(sums, lengths, out=np.full(len(lengths), np.nan),
                     where=np.asarray(lengths) > 0)
