"""Fit a seasonal curve with a gradient derived by hand."""
import numpy as np

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10


def model(p):
    a, b, c, A, phi = p
    return a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi)


def loss(p):
    return ((model(p) - Y) ** 2).mean()


def grad(p):
    a, b, c, A, phi = p
    e = model(p) - Y
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.mean(), (e * T).mean(), (e * T ** 2).mean(), (e * s).mean(), (e * A * co).mean()])


def num_grad(f, x, h=1e-5):
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(x.size):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g


check_rng = np.random.default_rng(0)
for _ in range(5):
    p = check_rng.normal(size=5)
    gap = np.abs(grad(p) - num_grad(loss, p)).max()
    print(f"at {p.round(2)}: largest gap {gap:.1e}")
