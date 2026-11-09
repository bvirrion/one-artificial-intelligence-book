"""The Hessian, from differences of gradients."""
import numpy as np


def num_grad(f, x, h=1e-5):
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(x.size):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g


def num_hess(grad, x, h=1e-5):
    """Each column is the change of the gradient along one input."""
    x = np.asarray(x, dtype=float)
    columns = []
    for j in range(x.size):
        up, down = x.copy(), x.copy()
        up[j] += h
        down[j] -= h
        columns.append((grad(up) - grad(down)) / (2 * h))
    return np.column_stack(columns)


def f(v):
    return v[0] ** 2 * v[1] + np.sin(v[1])


def grad(v):
    return np.array([2 * v[0] * v[1], v[0] ** 2 + np.cos(v[1])])


v = np.array([1.0, 2.0])
H = num_hess(grad, v)
print(H.round(6))
print("by hand:  ", np.array([[2 * v[1], 2 * v[0]], [2 * v[0], -np.sin(v[1])]]).round(6).tolist())
print("asymmetry:", abs(H[0, 1] - H[1, 0]))
print("from nudging num_grad twice, gap:", np.abs(num_hess(lambda p: num_grad(f, p), v) - H).max())
