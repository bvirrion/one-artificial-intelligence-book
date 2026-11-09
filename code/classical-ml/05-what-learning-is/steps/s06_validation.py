import warnings

import numpy as np


def sample(n, rng):
    """A noisy sine on the unit interval: the source we pretend not to know."""
    x = rng.uniform(0, 1, n)
    return x, np.sin(2 * np.pi * x) + rng.normal(0, 0.25, n)


def mse(coefficients, x, y):
    return np.mean((np.polyval(coefficients, x) - y) ** 2)


def choose_degree(x, y, degrees=range(0, 16)):
    """Fit on the first two thirds, choose on the rest; the points came in no order."""
    cut = len(x) * 2 // 3
    errors = []
    for degree in degrees:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = np.polyfit(x[:cut], y[:cut], degree)
        errors.append(mse(fit, x[cut:], y[cut:]))
    best = int(np.argmin(errors))
    return degrees[best], errors[best]


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    x, y = sample(30, rng)
    x_test, y_test = sample(1000, rng)
    degree, score = choose_degree(x, y)
    fit = np.polyfit(x, y, degree)
    print(f"chosen degree {degree}  validation error {score:.4f}  test error {mse(fit, x_test, y_test):.4f}")
