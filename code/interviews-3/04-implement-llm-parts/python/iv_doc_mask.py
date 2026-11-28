import numpy as np


def doc_positions(doc):
    """Position of each token inside its own document, for a packed row of doc ids
    in which each document is contiguous: 0, 1, 2, 0, 1, 0, ..."""
    doc = np.asarray(doc)
    start = np.r_[True, doc[1:] != doc[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(doc)), 0))
    return np.arange(len(doc)) - first


def packed_attention(q, k, v, doc):
    """Causal attention inside each document of a packed row, never across.
    q, k, v: (T, d); doc: (T,) document id of each position."""
    T, d = q.shape
    doc = np.asarray(doc)
    allowed = np.tril(np.ones((T, T), dtype=bool)) & (doc[:, None] == doc[None, :])
    s = np.where(allowed, q @ k.T / np.sqrt(d), -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))  # the diagonal is always allowed
    return p / p.sum(-1, keepdims=True) @ v
