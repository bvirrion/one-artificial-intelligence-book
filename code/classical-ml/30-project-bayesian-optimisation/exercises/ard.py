"""Exercise 7: one length-scale per coordinate, chosen by the evidence, on the 20-dimensional run."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_loop import bayes_opt  # noqa: E402
from s09_noise_floor import Surrogate  # noqa: E402
from s12_irrelevant import draw  # noqa: E402


def neg_evidence(theta, U, z):
    lengths, noise = np.exp(theta[:-1]), np.exp(theta[-1])
    d2 = (((U[:, None, :] - U[None, :, :]) / lengths) ** 2).sum(-1)
    try:
        L = np.linalg.cholesky(np.exp(-0.5 * d2) + (noise + 1e-6) * np.eye(len(U)))
    except np.linalg.LinAlgError:
        return 1e10
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, z))
    return 0.5 * z @ alpha + np.log(np.diag(L)).sum()


def fit():
    U, v = bayes_opt(0, U0=draw(0, 8, 20), surrogate=Surrogate)
    z = (v - v.mean()) / v.std()
    start = np.r_[np.log(np.full(20, 0.8)), np.log(1e-2)]
    bounds = [(np.log(0.05), np.log(100.0))] * 20 + [(np.log(1e-6), np.log(1.0))]
    res = minimize(neg_evidence, start, args=(U, z), method="L-BFGS-B", bounds=bounds)
    iso = min(neg_evidence(np.r_[np.log(np.full(20, ell)), np.log(n)], U, z)
              for ell in (0.1, 0.2, 0.3, 0.5, 0.8) for n in (1e-6, 1e-3, 1e-2, 1e-1))
    lengths = np.exp(res.x[:-1])
    return (np.round(lengths[:4], 2).tolist(), round(float(np.median(lengths[4:])), 2),
            int(np.sum(lengths[4:] < 1)), round(float(-res.fun), 2), round(float(-iso), 2))


if __name__ == "__main__":
    knobs, median, short, ard, iso = fit()
    print(f"length-scales of the four knobs {knobs}; of the 16 ignored coordinates median {median},"
          f" {short} below 1")
    print(f"log evidence, less a constant: one length per coordinate {ard}, one length for all {iso}")
