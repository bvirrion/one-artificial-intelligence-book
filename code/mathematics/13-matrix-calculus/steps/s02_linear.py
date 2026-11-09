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


A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
rng = np.random.default_rng(0)
for _ in range(3):
    x = rng.normal(size=3)
    print("gap to A at", x.round(2), ":", np.abs(num_jac(lambda v: A @ v, x) - A).max())
