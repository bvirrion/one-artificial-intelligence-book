"""Exercise 8: coordinate descent slows as columns correlate."""
import common  # noqa: F401
import numpy as np
from s06_coordinate import lasso


def main():
    rows = []
    rng = np.random.default_rng(5)
    base = rng.normal(size=(200, 4))
    noise = rng.normal(size=200)
    for rho in (0.0, 0.5, 0.9, 0.99, 0.999):
        shared = rng.normal(size=200)
        X = np.sqrt(rho) * shared[:, None] + np.sqrt(1 - rho) * base
        y = X @ np.array([1.0, -1.0, 0.5, 0.0]) + 0.5 * noise
        w, _, sweeps = lasso(X, y, 0.01, sweeps=200000, tol=1e-8)
        rows.append((rho, sweeps, int(np.sum(w != 0))))
    return rows


if __name__ == "__main__":
    for rho, sweeps, kept in main():
        print(f"correlation {rho:5.3f}  sweeps {sweeps}  nonzero {kept}")
