"""Exercise 7: with a tiny shared variance, EM's means are k-means' centres from the same start."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_gmm import groups  # noqa: E402
from s10_hard_limit import shared_variance_em  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402


def main():
    X, _ = groups()
    start = X[[0, 1, 2]]
    mu, r = shared_variance_em(X, start, 1e-4, iters=300)
    centres = KMeans(3, init=start, n_init=1, tol=0).fit(X).cluster_centers_
    return float(f"{np.abs(mu - centres).max():.1e}"), round(float(r.max(1).min()), 6)


if __name__ == "__main__":
    print(main())
