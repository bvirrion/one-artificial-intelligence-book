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


def f(v):
    x, y = v
    return np.array([x * y, x + np.sin(y), y ** 2])


def jac_f(v):
    x, y = v
    return np.array([[y, x], [1.0, np.cos(y)], [0.0, 2 * y]])


v = np.array([1.0, 2.0])
print(num_jac(f, v).round(6))
print("shape:", num_jac(f, v).shape, " (3 outputs, 2 inputs)")
print("gap to the formula:", np.abs(num_jac(f, v) - jac_f(v)).max())
