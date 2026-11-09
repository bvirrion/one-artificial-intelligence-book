import warnings

import numpy as np


def sample(n, rng):
    """A noisy sine on the unit interval: the source we pretend not to know."""
    x = rng.uniform(0, 1, n)
    return x, np.sin(2 * np.pi * x) + rng.normal(0, 0.25, n)


def mse(coefficients, x, y):
    return np.mean((np.polyval(coefficients, x) - y) ** 2)


rng = np.random.default_rng(1)
x, y = sample(30, rng)
x_new, y_new = sample(1000, rng)
print("degree  training  new points")
for degree in range(0, 16):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = np.polyfit(x, y, degree)
    print(f"{degree:6d} {mse(fit, x, y):9.4f} {mse(fit, x_new, y_new):11.4f}")
