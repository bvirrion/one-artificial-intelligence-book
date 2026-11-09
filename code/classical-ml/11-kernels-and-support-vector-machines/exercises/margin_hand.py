"""Exercise 3: four points, and the widest margin by hand and by SMO."""
import common  # noqa: F401
import numpy as np
from s05_smo_core import smo, weights


def main():
    X = np.array([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0], [-1.0, 0.0]])
    y = np.array([1.0, 1.0, -1.0, -1.0])
    alpha, b, _ = smo(X @ X.T, y, C=1000.0, tol=1e-6)
    w = weights(alpha, y, X)
    return w, b, alpha, 2 / np.linalg.norm(w)


if __name__ == "__main__":
    w, b, alpha, margin = main()
    print("w", np.round(w, 4), "b", round(b, 4), "alpha", np.round(alpha, 4), f"margin {margin:.4f}")
