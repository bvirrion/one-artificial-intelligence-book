"""Exercise 8: a partial M step, halfway from the old means to the new, still never lowers the log-likelihood."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_gmm import groups, m_step  # noqa: E402
from s08_underflow import log_e_step  # noqa: E402


def main(iters=40):
    X, _ = groups()
    w, mu, cov = np.full(3, 1 / 3), X[[0, 1, 2]], np.array([np.eye(2)] * 3)
    full, half = [], []
    for run, out in ((1.0, full), (0.5, half)):
        w2, mu2, cov2 = w, mu, cov
        for _ in range(iters):
            r, ll = log_e_step(X, w2, mu2, cov2)
            out.append(ll)
            nw, nmu, _ = m_step(X, r)
            mu2 = mu2 + run * (nmu - mu2)  # half: the means move only halfway
            cov2 = np.array([((r[:, k, None] * (X - mu2[k])).T @ (X - mu2[k])) / r[:, k].sum() for k in range(3)])
            w2 = nw  # the covariances are the best ones for the means actually used, so the bound still rises
    rises = all(b >= a - 1e-9 for a, b in zip(half, half[1:], strict=False))
    return rises, round(full[-1], 2), round(half[-1], 2), round(full[10], 2), round(half[10], 2)


if __name__ == "__main__":
    print(main())
