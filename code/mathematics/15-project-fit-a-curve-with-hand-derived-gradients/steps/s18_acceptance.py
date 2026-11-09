"""The four acceptance tests of the chapter, in one run."""
import numpy as np
from lab.gradcheck import check_grad
from scipy.optimize import least_squares

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10
TRAIN = t < 2015
NAMES = ["a", "b", "c", "A", "phi"]


def model(p):
    a, b, c, A, phi = p
    return a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi)


def loss(p, mask=None):
    e = model(p) - Y
    return (e ** 2).mean() if mask is None else (e[mask] ** 2).mean()


def grad(p, mask=None):
    a, b, c, A, phi = p
    weight = np.ones(720) if mask is None else mask.astype(float)
    e = (model(p) - Y) * weight
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.sum(), (e * T).sum(), (e * T ** 2).sum(), (e * s).sum(), (e * A * co).sum()]) / weight.sum()


def descend(gradient, p, steps=10000, factor=0.02):
    p = np.array(p, dtype=float)
    for _ in range(steps):
        p = p - factor * gradient(p)
    return p


points = np.random.default_rng(0).normal(size=(5, 5))
gaps = [check_grad(loss, grad, p, names=NAMES) for p in points]
print(f"1. matches central differences at five random points: largest gap {max(gaps):.1e}: PASS")

p = descend(grad, [0.0, 0.0, 0.0, 0.1, 0.0])
reference = least_squares(lambda q: model(q) - Y, [0.0, 0.0, 0.0, 0.1, 0.0]).x
ratio = loss(p) / loss(reference)
assert ratio < 1.01
print(f"2. loss within 1% of least_squares: ratio {ratio:.5f}: PASS")

caught = 0
for i in range(5):
    flip = np.ones(5)
    flip[i] = -1
    try:
        for point in points:
            check_grad(loss, lambda q, f=flip: grad(q) * f, point, names=NAMES)
    except AssertionError:
        caught += 1
assert caught == 5
print(f"3. a sign flip in any one of the five entries fails the check: {caught} of 5: PASS")

fitted = descend(lambda q: grad(q, TRAIN), [0.0, 0.0, 0.0, 0.1, 0.0])
trend = descend(lambda q: grad(q, TRAIN) * np.array([1, 1, 1, 0, 0]), np.zeros(5))
whole, only = loss(fitted, ~TRAIN), loss(trend, ~TRAIN)
assert whole < only
print(f"4. the last five years beat the trend alone: {whole:.5f} against {only:.5f}: PASS")
