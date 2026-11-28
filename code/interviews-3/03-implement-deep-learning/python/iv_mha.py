import numpy as np
from iv_sdpa import attention


def multi_head(x, w_in, b_in, w_out, b_out, heads, pad=None):
    """Self-attention with PyTorch's packed layout: w_in (3d, d) holds the
    query, key and value projections stacked. x: (batch, T, d).
    pad: (batch, T), True at padded key positions, which no query may see."""
    B, T, d = x.shape
    q, k, v = np.split(x @ w_in.T + b_in, 3, axis=-1)

    def split(t):  # (B, T, d) -> (B, heads, T, d / heads)
        return t.reshape(B, T, heads, d // heads).transpose(0, 2, 1, 3)

    # (B, 1, 1, T): the same keys hidden for every head and every query
    mask = None if pad is None else ~pad[:, None, None, :]
    o = attention(split(q), split(k), split(v), mask=mask)
    o = o.transpose(0, 2, 1, 3).reshape(B, T, d)  # heads back side by side
    return o @ w_out.T + b_out
