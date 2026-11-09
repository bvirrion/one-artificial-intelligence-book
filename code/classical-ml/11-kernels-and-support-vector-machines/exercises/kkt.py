"""Exercise 4: the KKT conditions, read off a finished run."""
import common  # noqa: F401
import numpy as np
from s05_smo_core import smo, weights
from s08_c_sweep import split


def main(C=1.0):
    X, y, _, _ = split()
    alpha, b, _ = smo(X @ X.T, y, C, tol=1e-4)
    w = weights(alpha, y, X)
    margin = y * (X @ w + b)
    free = (alpha > 1e-6) & (alpha < C - 1e-6)
    at_zero, at_c = alpha <= 1e-6, alpha >= C - 1e-6
    return {"sum": float(np.sum(alpha * y)), "free": int(free.sum()), "at C": int(at_c.sum()),
            "free worst": float(np.max(np.abs(margin[free] - 1))),
            "zero min": float(margin[at_zero].min()), "C max": float(margin[at_c].max())}


if __name__ == "__main__":
    print(main())
