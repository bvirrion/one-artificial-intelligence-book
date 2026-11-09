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
g = grad(v)
H = num_hess(grad, v)
last_one = last_two = None
print("     step    true change   first order  second order    fell by")
for size in (0.2, 0.1, 0.05, 0.025):
    d = np.array([size, -size / 2])
    true = f(v + d) - f(v)
    one = g @ d
    two = g @ d + 0.5 * d @ H @ d
    note = "" if last_two is None else f"{last_one / abs(true - one):6.2f} {last_two / abs(true - two):6.2f}"
    print(f"{size:9.3f} {true:14.6f} {one:13.6f} {two:13.6f}    {note}")
    last_one, last_two = abs(true - one), abs(true - two)
