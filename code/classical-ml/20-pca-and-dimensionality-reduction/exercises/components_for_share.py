"""Exercise 3: how many components keep 90, 95 and 99 percent of the variance of the digits."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_pca import pca  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402


def main():
    X, _ = load_digits(return_X_y=True)
    mean, S, Vt = pca(X)
    cumulative = np.cumsum(S**2) / (S**2).sum()
    zero = int(np.sum(S < 1e-8 * S[0]))
    return {q: int(np.searchsorted(cumulative, q) + 1) for q in (0.9, 0.95, 0.99)}, zero


if __name__ == "__main__":
    print(main())
