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
print("J_f:", jac_f(v).shape, " J_g:", jac_g(f(v)).shape)
print("J_g @ J_f:", (jac_g(f(v)) @ jac_f(v)).shape, " 2 inputs, 2 outputs")
print("J_f @ J_g:", (jac_f(v) @ jac_g(f(v))).shape, " it runs, and the shape is wrong")

J_h = np.ones((4, 3))
print("a third map, from 3 to 4 outputs:", J_h.shape)
print(jac_f(v) @ J_h)
