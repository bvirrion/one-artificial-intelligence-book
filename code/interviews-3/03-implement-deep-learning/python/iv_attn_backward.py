import numpy as np


def attn_forward(q, k, v, causal=True):
    """Single head, (T, d) inputs; returns the output and what backward needs."""
    T, d = q.shape
    s = q @ k.T / np.sqrt(d)
    if causal:
        s = np.where(np.tril(np.ones((T, T), dtype=bool)), s, -np.inf)
    p = np.exp(s - s.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p @ v, p


def attn_backward(q, k, v, p, g):
    """Gradients in q, k and v from the output gradient g."""
    dv = p.T @ g  # out = p v
    dp = g @ v.T
    ds = p * (dp - (dp * p).sum(1, keepdims=True))  # the softmax VJP, row by row
    # masked entries have p = 0, so ds is 0 there: the mask needs no special case
    scale = 1.0 / np.sqrt(q.shape[1])
    return ds @ k * scale, ds.T @ q * scale, dv
