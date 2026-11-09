"""Jacobians, always checked against nudging."""
import numpy as np


def num_jac(f, x, h=1e-5):
    """m by n: row i is output i, column j is input j."""
    x = np.asarray(x, dtype=float)
    columns = []
    for j in range(x.size):
        up = x.copy()
        down = x.copy()
        up[j] += h
        down[j] -= h
        columns.append((f(up) - f(down)) / (2 * h))
    return np.column_stack(columns)


rng = np.random.default_rng(4)
widths = [6, 5, 4, 3]
Js = [rng.normal(size=(widths[i + 1], widths[i])) for i in range(3)]
full = Js[2] @ Js[1] @ Js[0]
print("the full Jacobian:", full.shape)

v = rng.normal(size=3)
out = v
for J in reversed(Js):
    out = out @ J
print("v.T J, left to right, gap to the full one:", np.abs(out - v @ full).max())

u = rng.normal(size=6)
out = u
for J in Js:
    out = J @ out
print("J u, right to left, gap to the full one:  ", np.abs(out - full @ u).max())
