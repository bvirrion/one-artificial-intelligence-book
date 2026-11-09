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


def g(u):
    return np.array([u[0] + u[1] * u[2], np.exp(u[0]) - u[2]])


def jac_g(u):
    return np.array([[1.0, u[2], u[1]], [np.exp(u[0]), 0.0, -1.0]])


v = np.array([0.5, 1.5])
J_f = jac_f(v)
J_g = jac_g(f(v))
print("J_f:", J_f.shape, " J_g:", J_g.shape, " J_g @ J_f:", (J_g @ J_f).shape)
print((J_g @ J_f).round(6))
print("gap to nudging the whole:", np.abs(J_g @ J_f - num_jac(lambda x: g(f(x)), v)).max())
