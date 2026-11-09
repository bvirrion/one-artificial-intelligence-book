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


p = np.array([0.0, 1.6, 0.12, 0.3, 1.0])
print("the loss near the truth:", loss(p).round(5))
print("the loss far from it:", loss(np.zeros(5)).round(3))
