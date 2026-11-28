import numpy as np


def merge_pair(ids, pair, new):
    """Replace each occurrence of `pair` by `new`, left to right without overlaps,
    with no Python loop over the positions."""
    a = np.asarray(ids)
    hit = (a[:-1] == pair[0]) & (a[1:] == pair[1])  # a match starting at i
    idx = np.arange(hit.size)
    first = hit & ~np.r_[False, hit[:-1]]  # a match that starts a run of matches
    start = np.maximum.accumulate(np.where(first, idx, 0))  # the run each i is in
    keep = hit & ((idx - start) % 2 == 0)  # 7 7 7 7 7: merge at 0 and 2, not 1 or 3
    out = a.copy()
    out[keep.nonzero()[0]] = new
    gone = np.zeros(a.size, dtype=bool)
    gone[keep.nonzero()[0] + 1] = True  # the second element of each merged pair
    return out[~gone]
