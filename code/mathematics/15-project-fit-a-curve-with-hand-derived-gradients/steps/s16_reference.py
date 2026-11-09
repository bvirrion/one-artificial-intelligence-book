"""Fit a seasonal curve with a gradient derived by hand."""
import numpy as np
from scipy.optimize import least_squares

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


def descend(gradient, p, factor, steps, marks=()):
    p = np.array(p, dtype=float)
    rows = {}
    for step in range(steps + 1):
        if step in marks:
            rows[step] = (loss(p), p.copy())
        p = p - factor * gradient(p)
    return p, rows


START = [0.0, 0.0, 0.0, 0.1, 0.0]
FACTOR = 0.02
p, _ = descend(grad, START, FACTOR, 10000)
result = least_squares(lambda q: model(q) - Y, START)
print(f"descent: {loss(p):.8f}   least_squares: {loss(result.x):.8f}   ratio {loss(p) / loss(result.x):.5f}")
print("descent:      ", p.round(4))
print("least_squares:", result.x.round(4))
A, phi = result.x[3], result.x[4]
twin = np.array([*result.x[:3], -A, phi + np.pi])
print(f"the same curve at A {-A:.4f}, phi {phi + np.pi:.4f}: loss {loss(twin):.8f}")
