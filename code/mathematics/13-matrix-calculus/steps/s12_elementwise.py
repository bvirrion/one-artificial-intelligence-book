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


x = np.array([-1.0, 0.0, 0.5, 2.0])
J = num_jac(np.tanh, x)
print(J.round(4))
print("off the diagonal, largest:", np.abs(J - np.diag(np.diag(J))).max())
slopes = 1 - np.tanh(x) ** 2
print("the diagonal, as a vector:", slopes.round(4))
v = np.array([1.0, 2.0, 3.0, 4.0])
print("v.T J as a matrix product:", (v @ J).round(4))
print("v * slopes, no matrix:    ", (v * slopes).round(4))
