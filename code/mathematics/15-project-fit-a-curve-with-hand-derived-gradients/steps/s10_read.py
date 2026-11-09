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
a, b, c, A, phi = p
print(f"amplitude: {10 * A:.3f} in the original units (generated with 3)")
print(f"phase: {phi % (2 * np.pi):.3f} radians (generated with 1)")
peak = ((np.pi / 2 - phi) % (2 * np.pi)) / (2 * np.pi) * 12
print(f"the yearly peak falls {peak:.2f} months into the year")
print(f"trend: {360 + 10 * a:.2f}, {10 * b:.2f}, {10 * c:.3f}  (generated with 340, 16, 1.2)")
