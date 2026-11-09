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
marks = (0, 10, 100, 1000, 3000, 10000)
p, rows = descend(grad, START, FACTOR, 10000, marks)
for step, (value, _) in rows.items():
    print(f"step {step:>5}: loss {value:.6f}")
print("a, b, c, A, phi:", p.round(3))
e = model(p) - Y
print(f"residuals: mean {e.mean():.5f}, std in the original units {10 * e.std():.3f}")
trend = np.polyval(np.polyfit(T, Y, 2), T)
print(f"residuals from the trend alone: std in the original units {10 * (trend - Y).std():.3f}")
