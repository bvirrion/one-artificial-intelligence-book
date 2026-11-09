"""Exercise 5: the explicit degree-3 map against its kernel, as the columns grow."""
import math
import time

import common  # noqa: F401
import numpy as np
from sklearn.preprocessing import PolynomialFeatures


def main():
    rows = []
    for d in (10, 30, 60, 100):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, d))
        start = time.perf_counter()
        features = PolynomialFeatures(3).fit_transform(X)
        explicit = features @ features.T
        middle = time.perf_counter()
        kernel = (1 + X @ X.T) ** 3
        end = time.perf_counter()
        assert explicit.shape == kernel.shape
        rows.append((d, features.shape[1], math.comb(d + 3, 3), middle - start, end - middle))
    return rows


if __name__ == "__main__":
    print("d   columns  C(d+3,3)  explicit s  kernel s (laptop)")
    for d, c, formula, a, b in main():
        print(f"{d:3d} {c:8d} {formula:9d} {a:11.4f} {b:9.5f}")
