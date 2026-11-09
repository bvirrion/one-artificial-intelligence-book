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
    return np.array([v[0] * v[1], v[0] + v[1]])


def jac_f(v):
    return np.array([[v[1], v[0]], [1.0, 1.0]])


def g(u):
    return np.array([u[0] ** 2, u[0] + 3 * u[1]])


def jac_g(u):
    return np.array([[2 * u[0], 0.0], [1.0, 3.0]])


v = np.array([1.0, 2.0])
right = jac_g(f(v)) @ jac_f(v)
wrong = jac_f(v) @ jac_g(f(v))
print("whole, by nudging:\n", num_jac(lambda x: g(f(x)), v).round(6))
print("J_g @ J_f:\n", right.round(6))
print("J_f @ J_g:\n", wrong.round(6))
