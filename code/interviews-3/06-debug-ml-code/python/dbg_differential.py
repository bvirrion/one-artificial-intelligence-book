import numpy as np


def slow_window_sums(x, w):
    """The reference: obviously right, and O(n w)."""
    return np.array([x[i:i + w].sum() for i in range(len(x) - w + 1)])


def differential(fast, rng, cases=200):
    """Count random inputs on which the fast version and the reference differ."""
    bad = 0
    for _ in range(cases):
        x = rng.integers(-5, 6, int(rng.integers(1, 30)))
        w = int(rng.integers(1, 6))
        if w <= len(x):
            bad += not np.array_equal(fast(x, w), slow_window_sums(x, w))
    return bad
