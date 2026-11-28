import numpy as np
from iv_causal_offset import causal_mask


class CachedAttention:
    """Single-head causal self-attention that keeps the keys and values of every
    position seen, so each call computes only the new positions."""

    def __init__(self, Wq, Wk, Wv):
        self.Wq, self.Wk, self.Wv = Wq, Wk, Wv
        self.K = np.zeros((0, Wk.shape[1]))
        self.V = np.zeros((0, Wv.shape[1]))

    def __call__(self, x):
        """x: (n, d), the next n positions (a prompt, or one token)."""
        self.K = np.concatenate([self.K, x @ self.Wk])  # append, never recompute
        self.V = np.concatenate([self.V, x @ self.Wv])
        q = x @ self.Wq
        s = q @ self.K.T / np.sqrt(q.shape[1])
        s = np.where(causal_mask(len(x), len(self.K)), s, -np.inf)
        p = np.exp(s - s.max(-1, keepdims=True))
        return p / p.sum(-1, keepdims=True) @ self.V
