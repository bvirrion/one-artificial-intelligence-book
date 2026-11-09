"""The check, moved into the project."""
import numpy as np
from lab.gradcheck import check_grad, numeric_grad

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
    return grad(p) * np.array([1, 1, 1, 1, -1])


NAMES = ["a", "b", "c", "A", "phi"]
p = np.random.default_rng(0).normal(size=5)
print("numeric_grad:", numeric_grad(loss, p).round(5))
print("largest gap, right gradient:", check_grad(loss, grad, p, names=NAMES))
print("a float32 point goes in as float64:", check_grad(loss, grad, p.astype(np.float32), names=NAMES))
check_grad(loss, bad_grad, p, names=NAMES)
