import numpy as np


def rolling_mean(x, w):
    """Mean of each window of w consecutive values (len(x) - w + 1 of them) in
    O(n) from one cumulative sum. The sum runs in float64 even for float32
    input: a long float32 cumulative sum loses the small differences."""
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    return ((c[w:] - c[:-w]) / w).astype(x.dtype)
