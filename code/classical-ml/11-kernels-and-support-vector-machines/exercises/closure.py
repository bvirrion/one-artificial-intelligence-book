"""Exercise 6: sums and products of kernels are kernels; differences are not. The smallest eigenvalue says so."""
import common  # noqa: F401
import numpy as np
from s10_rings import rbf


def main():
    X = np.random.default_rng(0).normal(size=(200, 3))
    a, b = rbf(X, X, 0.5), (1 + X @ X.T) ** 2
    rows = {"rbf": a, "poly": b, "sum": a + b, "product": a * b, "difference": a - b, "scaled by 3": 3 * a}
    return {name: float(np.linalg.eigvalsh(m)[0]) for name, m in rows.items()}


if __name__ == "__main__":
    for name, value in main().items():
        print(f"{name:12s} smallest eigenvalue {value:12.4f}")
