"""Exercise 6: forward differences against central, in evaluations and in error."""
import numpy as np


def f(v):
    return np.sin(v).sum() + (v[:-1] * v[1:]).sum()


def grad(v):
    g = np.cos(v)
    g[:-1] += v[1:]
    g[1:] += v[:-1]
    return g


def central(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in range(len(x)):
        d = np.zeros_like(x)
        d[i] = h
        g[i] = (f(x + d) - f(x - d)) / (2 * h)
    return g


def forward(f, x, h=1e-8):
    g = np.zeros_like(x)
    base = f(x)
    for i in range(len(x)):
        d = np.zeros_like(x)
        d[i] = h
        g[i] = (f(x + d) - base) / h
    return g


if __name__ == "__main__":
    x = np.random.default_rng(0).normal(size=100)
    print("evaluations for 100 inputs: forward", 101, " central", 200)
    forward_error = np.abs(forward(f, x) - grad(x)).max()
    central_error = np.abs(central(f, x) - grad(x)).max()
    print(f"largest error: forward {forward_error:.2e}, central {central_error:.2e}")
