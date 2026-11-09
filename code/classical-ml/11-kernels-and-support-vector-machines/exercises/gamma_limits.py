"""Exercise 8: RBF at the two ends. With a huge gamma the Gram matrix tends to the identity."""
import common  # noqa: F401
import numpy as np
from s05_smo_core import smo
from s10_rings import decision, rbf, rings


def main():
    X, y, Xt, _ = rings(noise=0.15)
    rows = []
    for gamma in (1e4, 1e6, 1e8):
        K = rbf(X, X, gamma)
        alpha, b, _ = smo(K, y, 1.0)
        off = float(np.max(np.abs(K - np.eye(len(y)))))
        far = decision(alpha, b, y, rbf(Xt, X, gamma))
        rows.append((gamma, off, float(np.mean(alpha >= 0.9)), float(np.mean(np.abs(far - b) < 1e-3)), float(b)))
    return rows, float(np.mean(y))


if __name__ == "__main__":
    rows, mean = main()
    print(f"mean label {mean:.3f}")
    print("gamma  largest off-identity  share alpha near C  test rows at f = b   b")
    for row in rows:
        print(f"{row[0]:.0e} {row[1]:15.2e} {row[2]:19.3f} {row[3]:19.3f} {row[4]:8.3f}")
