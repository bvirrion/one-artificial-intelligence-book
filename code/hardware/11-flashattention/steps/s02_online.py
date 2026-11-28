"""The online softmax: one pass over a vector in chunks, keeping the largest value seen, m, and
the sum of exp(x - m) over what has been seen, s. When a chunk raises m, the sum so far is
rescaled by exp(m_old - m_new). Checked against the softmax computed with the whole vector."""
import numpy as np


def online_normaliser(x, chunk):
    m, s = -np.inf, 0.0
    for start in range(0, len(x), chunk):
        c = x[start:start + chunk]
        m_new = max(m, c.max())
        s = s * np.exp(m - m_new) + np.exp(c - m_new).sum()
        m = m_new
    return m, s


if __name__ == "__main__":
    x = np.random.default_rng(0).standard_normal(1000) * 20
    for chunk in (1, 7, 100, 1000):
        m, s = online_normaliser(x, chunk)
        y = np.exp(x - m) / s
        ref = np.exp(x - x.max()) / np.exp(x - x.max()).sum()
        diff = np.abs(y - ref).max()
        print(f"chunks of {chunk:4d}: m = {m:.4f}, max |difference| {diff:.1e}")
