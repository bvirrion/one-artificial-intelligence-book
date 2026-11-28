import numpy as np


def bootstrap(n, rng):
    """n row indices drawn with replacement, and the mask of rows never drawn."""
    idx = rng.integers(0, n, size=n)
    oob = np.ones(n, dtype=bool)
    oob[idx] = False
    return idx, oob
