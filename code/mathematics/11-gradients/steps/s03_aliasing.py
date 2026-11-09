"""Leave out the copies: the nudges pile up in x itself."""
import numpy as np


def bad_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in range(len(x)):
        up = x
        up[i] += h
        down = x
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g


def f(v):
    return (v ** 2).sum()


x = np.arange(1.0, 6.0)
print("x before:", x)
print("gradient:", bad_grad(f, x))
print("x after: ", x)
