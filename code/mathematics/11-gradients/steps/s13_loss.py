"""A line's loss on many points: the gradient by formula, by nudging, and the bill."""
import numpy as np


class Counted:
    def __init__(self, f):
        self.f, self.calls = f, 0

    def __call__(self, v):
        self.calls += 1
        return self.f(v)


def num_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in range(len(x)):
        up = x.copy()
        up[i] += h
        down = x.copy()
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g


rng = np.random.default_rng(1)
xs = rng.uniform(-1, 1, size=200)
ys = 1.5 * xs + 0.3 + rng.normal(scale=0.1, size=200)


def loss(p):
    return ((p[0] * xs + p[1] - ys) ** 2).mean()


def grad(p):
    e = p[0] * xs + p[1] - ys
    return np.array([2 * (e * xs).mean(), 2 * e.mean()])


p = np.array([0.0, 0.0])
print("by formula:", grad(p).round(8), " gap to nudging:", np.abs(grad(p) - num_grad(loss, p)).max())

for n in (2, 100, 10_000):
    counted = Counted(lambda v: (v ** 2).sum())
    num_grad(counted, np.ones(n))
    print(f"{n:6d} inputs: {counted.calls:6d} evaluations")
