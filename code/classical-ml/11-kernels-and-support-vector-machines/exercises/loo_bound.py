"""Exercise 7: leave-one-out error is at most the share of support vectors. Measured for a hard-margin machine."""
import common  # noqa: F401
import numpy as np
from s04_hinge import clouds
from s05_smo_core import smo, weights


def main(gap=3.0, n=100):
    X, y = clouds(n, gap=gap, seed=3)
    alpha, _, _ = smo(X @ X.T, y, C=1000.0)
    support = np.flatnonzero(alpha > 1e-6)
    wrong = 0
    changed = 0
    w0 = weights(alpha, y, X)
    for i in range(n):
        keep = np.arange(n) != i
        a, b, _ = smo(X[keep] @ X[keep].T, y[keep], C=1000.0)
        w = weights(a, y[keep], X[keep])
        wrong += int(np.sign(X[i] @ w + b) != y[i])
        changed += int(not np.allclose(w, w0, atol=1e-3))
    return len(support), n, wrong, changed


if __name__ == "__main__":
    s, n, wrong, changed = main()
    print(f"support vectors {s} of {n}  bound {s / n:.3f}  LOO error {wrong / n:.3f}  fits that changed {changed}")
