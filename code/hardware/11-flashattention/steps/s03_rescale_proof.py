"""The identity behind the rescale: if s_old is the sum of exp(x - m_old) over the values seen,
and m_new >= m_old, then s_old * exp(m_old - m_new) is their sum of exp(x - m_new). Checked in
float64 on 10,000 random pairs of chunks, and the largest relative gap printed."""
import numpy as np

g = np.random.default_rng(1)
worst = 0.0
for _ in range(10_000):
    a, b = g.standard_normal(g.integers(1, 20)) * 10, g.standard_normal(g.integers(1, 20)) * 10
    m_old, m_new = a.max(), max(a.max(), b.max())
    s_old = np.exp(a - m_old).sum()
    left = s_old * np.exp(m_old - m_new)          # the rescaled running sum
    right = np.exp(a - m_new).sum()               # the sum computed afresh at the new max
    worst = max(worst, abs(left - right) / right)
print(f"10,000 pairs; largest relative gap {worst:.1e}")
