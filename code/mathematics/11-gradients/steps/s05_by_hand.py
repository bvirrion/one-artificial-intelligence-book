"""Partial derivatives by hand, checked against num_grad."""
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


def grad(v):
    return np.array([2 * v[0] * v[1], v[0] ** 2 + np.cos(v[1])])


for point in ((1.0, 2.0), (-0.7, 1.3)):
    v = np.array(point)
    print(point, "by hand:", grad(v).round(8), " gap:", np.abs(grad(v) - num_grad(f, v)).max())
