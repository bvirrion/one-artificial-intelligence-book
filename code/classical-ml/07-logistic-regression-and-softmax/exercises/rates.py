"""Exercise 5: learning rates on the raw table."""
import warnings

import common  # noqa: F401
import numpy as np
from s02_loss import log_loss
from s03_gradient import gradient
from s06_scale import standardise, table


def run(X, y, rate, steps=5000):
    w, b = np.zeros(X.shape[1]), 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(steps):
            g, gb = gradient(w, b, X, y)
            w, b = w - rate * g, b - rate * gb
        return float(log_loss(w, b, X, y))


def main():
    X_raw, y, X_new_raw, _ = table()
    X, _ = standardise(X_raw, X_new_raw)
    raw = [(rate, run(X_raw, y, rate)) for rate in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)]
    scaled = [(rate, run(X, y, rate)) for rate in (5.0, 1.0, 0.5, 0.1)]
    return raw, scaled


if __name__ == "__main__":
    raw, scaled = main()
    for rate, loss in raw:
        print(f"raw    rate {rate:.0e} loss {loss:.4f}")
    for rate, loss in scaled:
        print(f"scaled rate {rate:.1f}  loss {loss:.4f}")
