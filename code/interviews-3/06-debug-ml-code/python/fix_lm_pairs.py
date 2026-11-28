import numpy as np


def lm_pairs(ids, T, starts):
    """Inputs and next-token targets (len(starts), T) from a stream of token ids."""
    x = np.stack([ids[s:s + T] for s in starts])
    y = np.stack([ids[s + 1:s + T + 1] for s in starts])  # one position ahead
    return x, y
