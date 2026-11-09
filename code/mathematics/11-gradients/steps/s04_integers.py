"""The input is an array of integers: the nudge is truncated away."""
import numpy as np


def num_grad(f, x, h=1e-5):
    g = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        up = x.copy()
        up[i] += h
        down = x.copy()
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g


def f(v):
    return (v ** 2).sum()


whole = np.array([1, 2])
print("gradient of the integer array:", num_grad(f, whole))
print("gradient of the float array:  ", num_grad(f, whole.astype(float)))

up = whole.copy()
up[0] += 1e-5
down = whole.copy()
down[0] -= 1e-5
print("nudged up:", up, " nudged down:", down, " dtype:", up.dtype)
