"""Exercise 1: nested models cannot lose on the training set; the fresh points owe nothing."""
import warnings

import common  # noqa: F401
import numpy as np
from numpy.polynomial import chebyshev
from s06_validation import sample


def errors(x, y, x_new, y_new, degree):
    fit = chebyshev.chebfit(2 * x - 1, y, degree)
    return (np.mean((chebyshev.chebval(2 * x - 1, fit) - y) ** 2),
            np.mean((chebyshev.chebval(2 * x_new - 1, fit) - y_new) ** 2))


def main(datasets=200):
    rng = np.random.default_rng(10)
    train_rises = test_rises = steps = 0
    for _ in range(datasets):
        x, y = sample(30, rng)
        x_new, y_new = sample(1000, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = [errors(x, y, x_new, y_new, d) for d in range(0, 11)]
        for a, b in zip(rows, rows[1:], strict=False):
            steps += 1
            train_rises += b[0] > a[0] + 1e-12
            test_rises += b[1] > a[1]
    return steps, train_rises, test_rises


if __name__ == "__main__":
    steps, train, test = main()
    print(f"steps {steps}, training error rose {train}, test error rose {test}")
