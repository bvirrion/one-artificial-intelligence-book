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


def bad_grad(p):
    a, b, c, A, phi = p
    e = model(p) - Y
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.mean(), (e * T).mean(), (e * T ** 2).mean(), (e * s).mean(), -(e * A * co).mean()])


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
def fit(gradient):
    p, _ = descend(gradient, START, FACTOR, 3000)
    return p


good, bad = fit(grad), fit(bad_grad)
print(f"final loss: right {loss(good):.5f}, wrong {loss(bad):.5f}")
start_loss = loss(np.array(START))
print(f"both fell, from {start_loss:.3f}: by {start_loss / loss(good):.0f} and by {start_loss / loss(bad):.0f} times")
print(f"amplitude in the original units: right {10 * good[3]:.3f}, wrong {10 * bad[3]:.3f}")
