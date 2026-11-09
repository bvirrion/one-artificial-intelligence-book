"""Exercise 7: the t-SNE gradient against finite differences of the KL divergence."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s07_tsne import affinities, kl  # noqa: E402


def gradient(P, Y):
    _, Q, W = kl(P, Y)
    M = (P - Q) * W
    return 4 * (M.sum(1)[:, None] * Y - M @ Y)


def main(seed=0, h=1e-6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(12, 5))
    P = affinities(X, perplexity=4.0)
    Y = rng.normal(size=(12, 2))
    G = gradient(P, Y)
    F = np.zeros_like(Y)
    for i in range(12):
        for d in range(2):
            E = np.zeros_like(Y)
            E[i, d] = h
            F[i, d] = (kl(P, Y + E)[0] - kl(P, Y - E)[0]) / (2 * h)
    return float(f"{np.abs(G - F).max():.1e}"), round(float(np.abs(G).max()), 4)


if __name__ == "__main__":
    print(main())
