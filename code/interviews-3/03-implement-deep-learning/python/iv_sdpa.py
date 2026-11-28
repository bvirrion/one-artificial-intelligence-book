import numpy as np


def attention(q, k, v, mask=None, causal=False):
    """softmax(q k^T / sqrt(d)) v over the last two axes. mask: True where a
    query may attend. A query that may attend to nothing returns zeros."""
    T, S = q.shape[-2], k.shape[-2]
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    allowed = np.ones((T, S), dtype=bool) if mask is None else mask
    if causal:
        allowed = allowed & np.tril(np.ones((T, S), dtype=bool))
    scores = np.where(allowed, scores, -np.inf)
    top = scores.max(-1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)  # a row of -inf: avoid inf - inf
    e = np.exp(scores - top)  # exp(-inf) = 0 for every masked entry
    total = e.sum(-1, keepdims=True)
    return e / np.where(total > 0, total, 1.0) @ v
