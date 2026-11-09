"""Gradient descent from five starts: on a bumpy curve, and on a bowl."""
import numpy as np


def bumpy(x):
    return x ** 2 / 4 + np.sin(3 * x), x / 2 + 3 * np.cos(3 * x)


def bowl(x):
    return x ** 2 / 4, x / 2


def descend(function, x, rate=0.05, steps=2_000):
    for _ in range(steps):
        x = x - rate * function(x)[1]
    return x


if __name__ == "__main__":
    for name, function in (("bumpy", bumpy), ("bowl", bowl)):
        ends = [np.round(descend(function, x0), 3) + 0.0 for x0 in (-4.0, -2.0, 0.0, 2.0, 4.0)]
        print(f"{name:>5}: ends at", "  ".join(f"{x:+.3f}" for x in ends),
              "  values", "  ".join(f"{function(x)[0]:+.3f}" for x in ends))
