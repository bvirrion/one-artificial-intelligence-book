import numpy as np


def dropout_forward(x, p, rng, training=True):
    """Inverted dropout: keep each entry with probability 1 - p and scale the
    kept ones by 1 / (1 - p), so nothing changes at evaluation."""
    if not training or p == 0.0:
        return x, None
    if p == 1.0:
        return np.zeros_like(x), np.zeros_like(x)
    mask = (rng.random(x.shape) >= p) / (1.0 - p)
    return x * mask, mask


def dropout_backward(g, mask):
    return g if mask is None else g * mask  # the same mask, scale included
