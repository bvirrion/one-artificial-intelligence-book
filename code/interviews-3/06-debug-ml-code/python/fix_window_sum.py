import numpy as np


def window_sums(x, w):
    """Sums of every window of w consecutive values: len(x) - w + 1 of them."""
    c = np.concatenate([[0], np.cumsum(x)])  # c[i] = sum of x[:i]
    return c[w:] - c[:-w]
