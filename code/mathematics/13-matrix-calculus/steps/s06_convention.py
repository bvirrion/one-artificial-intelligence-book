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


a = np.array([1.0, -2.0, 3.0])
x = np.array([0.5, 0.25, 2.0])
J = num_jac(lambda v: a @ v, x)
print("one output, three inputs: the Jacobian has shape", J.shape)
print("the gradient, its transpose, has shape", J[0].shape, " the shape of x")
print("gradient of a.x:", J[0].round(6), " a:", a)
