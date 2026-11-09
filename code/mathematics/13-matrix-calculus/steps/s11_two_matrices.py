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


rng = np.random.default_rng(3)
A = rng.normal(size=(2, 4))
B = rng.normal(size=(4, 3))
x = rng.normal(size=3)
y = rng.normal(size=2)
e = A @ B @ x - y

grad_A = 2 * np.outer(e, B @ x)
grad_B = 2 * np.outer(A.T @ e, x)
print("A:", A.shape, " its gradient:", grad_A.shape)
print("B:", B.shape, " its gradient:", grad_B.shape)


def loss_A(a):
    r = a.reshape(A.shape) @ B @ x - y
    return r @ r


def loss_B(b):
    r = A @ b.reshape(B.shape) @ x - y
    return r @ r


print("gap, A:", np.abs(grad_A - num_jac(loss_A, A.ravel())[0].reshape(A.shape)).max())
print("gap, B:", np.abs(grad_B - num_jac(loss_B, B.ravel())[0].reshape(B.shape)).max())
