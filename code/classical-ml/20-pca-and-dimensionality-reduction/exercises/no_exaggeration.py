"""Exercise 6: our t-SNE on 300 digits with and without early exaggeration."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s07_tsne import affinities, kl  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402


def run(P, exaggerate, iters=500, rate=100.0, seed=0):
    Y = np.random.default_rng(seed).normal(0, 1e-4, (len(P), 2))
    velocity = np.zeros_like(Y)
    for t in range(iters):
        e, momentum = (12.0, 0.5) if (t < 100 and exaggerate) else (1.0, 0.5 if t < 100 else 0.8)
        _, Q, W = kl(P, Y)
        M = (e * P - Q) * W
        velocity = momentum * velocity - rate * 4 * (M.sum(1)[:, None] * Y - M @ Y)
        Y = Y + velocity
    return Y


def same_digit(Y, y):
    d = ((Y[:, None] - Y[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    return round(float(np.mean(y[d.argmin(1)] == y)), 3)


def main():
    X, y = load_digits(return_X_y=True)
    X, y = X[:300], y[:300]
    P = affinities(X)
    out = {}
    for exaggerate in (True, False):
        Y = run(P, exaggerate)
        out[exaggerate] = (round(kl(P, Y)[0], 4), same_digit(Y, y))
    return out


if __name__ == "__main__":
    print(main())
