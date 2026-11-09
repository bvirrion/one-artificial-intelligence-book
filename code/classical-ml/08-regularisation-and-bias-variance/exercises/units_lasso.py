"""Exercise 5: a lasso on columns in different units keeps the wrong ones."""
import common  # noqa: F401
import numpy as np
from s06_coordinate import lasso


def main(seed=2, n=200):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = X[:, 0] + X[:, 1] + 0.1 * X[:, 2] + rng.normal(0, 0.5, n)
    units = np.array([1.0, 0.001, 1.0, 1000.0])  # a column in thousands, a column in thousandths
    raw = X * units
    w_raw = lasso(raw, y, 0.1, sweeps=5000)[0]
    w_std = lasso(raw / raw.std(axis=0), y, 0.1, sweeps=5000)[0]
    return w_raw != 0, w_std != 0


if __name__ == "__main__":
    print("kept on raw columns", main()[0], " after scaling", main()[1])
