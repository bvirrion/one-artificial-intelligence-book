"""Fit a seasonal curve with a gradient derived by hand."""
import numpy as np

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
y = 340 + 16 * (t - 1990) / 10 + 1.2 * ((t - 1990) / 10) ** 2 + 3 * np.sin(2 * np.pi * t + 1.0)
y = y + rng.normal(scale=0.3, size=720)


def model(p):
    a, b, c, A, phi = p
    return a + b * t + c * t ** 2 + A * np.sin(2 * np.pi * t + phi)


def loss(p):
    return ((model(p) - y) ** 2).mean()


def grad(p):
    a, b, c, A, phi = p
    e = model(p) - y
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.mean(), (e * t).mean(), (e * t ** 2).mean(), (e * s).mean(), (e * A * co).mean()])


p = np.array([0.0, 0.0, 0.0, 0.1, 0.0])
for step in range(6):
    print(f"step {step}: loss {loss(p):.3g}")
    p = p - 0.02 * grad(p)
print(f"curvature in c: {2 * (t ** 4).mean():.3g}  in a: 2.0")
print(f"the largest safe factor is below {2 / (2 * (t ** 4).mean()):.3g}")
