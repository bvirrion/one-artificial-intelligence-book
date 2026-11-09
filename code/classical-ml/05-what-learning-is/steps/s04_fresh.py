import numpy as np


def sample(n, rng):
    """A noisy sine on the unit interval: the source we pretend not to know."""
    x = rng.uniform(0, 1, n)
    return x, np.sin(2 * np.pi * x) + rng.normal(0, 0.25, n)


def mse(coefficients, x, y):
    return np.mean((np.polyval(coefficients, x) - y) ** 2)


rng = np.random.default_rng(0)
x, y = sample(10, rng)
x_new, y_new = sample(1000, rng)
for degree in (1, 3, 9):
    fit = np.polyfit(x, y, degree)
    print(f"degree {degree}: training error {mse(fit, x, y):.2e}  error on new points {mse(fit, x_new, y_new):.4f}")
