"""The same thing for any number of inputs: a copy per coordinate."""
import numpy as np


def num_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in range(len(x)):
        up = x.copy()
        up[i] += h
        down = x.copy()
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g


def f(v):
    return v[0] ** 2 * v[1] + np.sin(v[1])


print("gradient at (1, 2):", num_grad(f, np.array([1.0, 2.0])))
print("a sum of squares in five inputs, at 1..5:", num_grad(lambda v: (v ** 2).sum(), np.arange(1.0, 6.0)))
