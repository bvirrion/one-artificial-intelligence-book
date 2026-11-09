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


rng = np.random.default_rng(1)
A = rng.normal(size=(5, 3))
b = rng.normal(size=5)
x = rng.normal(size=3)


def loss(v):
    e = A @ v - b
    return e @ e


e = A @ x - b
print("J of L in e:", (2 * e).shape, " J of e in x:", A.shape)
formula = 2 * A.T @ e
print("2 A.T e:", formula.round(6))
print("gap to nudging:", np.abs(formula - num_jac(loss, x)[0]).max())

row = A[0]
e_row = row @ x - b[0]
print("one data row, 2 e x_i:", (2 * e_row * row).round(6))
print("one data row, 2 A.T e:", (2 * row[None].T @ np.array([e_row])).round(6))
