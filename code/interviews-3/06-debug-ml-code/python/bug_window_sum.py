import numpy as np


def window_sums(x, w):
    """Sums of every window of w consecutive values: len(x) - w + 1 of them."""
    c = np.cumsum(x)
    return c[w:] - c[:-w]
