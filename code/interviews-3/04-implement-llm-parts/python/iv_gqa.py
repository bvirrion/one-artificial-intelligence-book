import numpy as np
from iv_causal_offset import causal_mask


def gqa_attention(q, k, v):
    """Causal attention with fewer key-value heads than query heads.
    q: (B, Hq, T, d); k, v: (B, Hkv, T, d); query head h reads kv head h // (Hq/Hkv)."""
    B, Hq, T, d = q.shape
    Hkv = k.shape[1]
    g = Hq // Hkv
    qg = q.reshape(B, Hkv, g, T, d)  # consecutive query heads share a kv head
    s = np.einsum("bkgtd,bksd->bkgts", qg, k) / np.sqrt(d)  # no copy of k or v
    s = np.where(causal_mask(T, T), s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("bkgts,bksd->bkgtd", p, v).reshape(B, Hq, T, d)
