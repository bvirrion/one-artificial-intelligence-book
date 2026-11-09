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
TRAIN = t < 2015


def on(mask, p):
    return ((model(p)[mask] - Y[mask]) ** 2).mean()


def train_grad(p):
    a, b, c, A, phi = p
    e = (model(p) - Y) * TRAIN
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.sum(), (e * T).sum(), (e * T ** 2).sum(), (e * s).sum(), (e * A * co).sum()]) / TRAIN.sum()


def trend_grad(p):
    return train_grad(p) * np.array([1, 1, 1, 0, 0])


fitted, _ = descend(train_grad, START, FACTOR, 10000)
trend, _ = descend(trend_grad, [0.0, 0.0, 0.0, 0.0, 0.0], FACTOR, 10000)
print("months to fit:", TRAIN.sum(), " months held out:", (~TRAIN).sum())
for name, p in (("trend only", trend), ("trend and cycle", fitted)):
    print(f"{name:>16}: fit {on(TRAIN, p):.5f}  last five years {on(~TRAIN, p):.5f}")
size = {name: 10 * on(~TRAIN, p) ** 0.5 for name, p in (("trend", trend), ("whole", fitted))}
print(f"held-out error, original units: trend {size['trend']:.3f}, whole {size['whole']:.3f}")
