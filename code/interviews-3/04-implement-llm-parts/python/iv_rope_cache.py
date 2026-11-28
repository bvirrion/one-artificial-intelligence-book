import numpy as np
from iv_kv_attention import CachedAttention
from iv_rope import rope


class RotaryCachedAttention(CachedAttention):
    """The cached attention with rotary positions: keys are rotated once, at their
    absolute position, when they enter the cache; queries at theirs."""

    def __call__(self, x):
        start = len(self.K)
        pos = np.arange(start, start + len(x))  # absolute, not 0 .. n - 1
        q, k = rope(x @ self.Wq, pos), rope(x @ self.Wk, pos)
        self.K = np.concatenate([self.K, k])
        self.V = np.concatenate([self.V, x @ self.Wv])
        s = q @ self.K.T / np.sqrt(q.shape[1])
        s = np.where(np.arange(len(self.K)) <= pos[:, None], s, -np.inf)
        p = np.exp(s - s.max(-1, keepdims=True))
        return p / p.sum(-1, keepdims=True) @ self.V
