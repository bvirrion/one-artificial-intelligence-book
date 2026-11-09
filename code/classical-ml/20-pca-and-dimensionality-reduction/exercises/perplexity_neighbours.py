"""Exercise 5: for one image, the width found for each perplexity, and how many neighbours hold 90 percent of p(j|i)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from sklearn.datasets import load_digits  # noqa: E402


def conditional(X, i, perplexity, steps=60):
    d2 = ((X - X[i]) ** 2).sum(1)
    d2 = np.delete(d2, i)
    lo, hi, beta = 0.0, np.inf, 1.0
    for _ in range(steps):
        p = np.exp(-(d2 - d2.min()) * beta)
        p /= p.sum()
        if -(p * np.log(p + 1e-300)).sum() > np.log(perplexity):
            lo, beta = beta, beta * 2 if hi == np.inf else (beta + hi) / 2
        else:
            hi, beta = beta, (lo + beta) / 2
    return p, beta


def main():
    X, _ = load_digits(return_X_y=True)
    out = {}
    for perplexity in (5, 30, 100):
        p, beta = conditional(X, 0, perplexity)
        q = np.sort(p)[::-1]
        out[perplexity] = (round(float(np.sqrt(1 / (2 * beta))), 2), int(np.searchsorted(np.cumsum(q), 0.9) + 1),
                           round(float(np.exp(-(p * np.log(p + 1e-300)).sum())), 2))
    return out


if __name__ == "__main__":
    print(main())
