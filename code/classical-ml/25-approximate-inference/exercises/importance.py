"""Exercise 8: importance sampling with the Laplace Gaussian as the proposal, for the evidence and the mean."""
import numpy as np
from s02_laplace import grid_truth, laplace, log_joint, make_data


def estimate(x, y, inflate, n=2000, seed=0):
    w, cov, _, _ = laplace(x, y)
    cov = cov * inflate**2
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(cov)
    z = rng.normal(size=(n, 2))
    draws = w + z @ L.T
    log_q = -0.5 * (z**2).sum(1) - np.log(2 * np.pi) - np.log(np.diag(L)).sum()
    log_r = log_joint(draws[:, 0], draws[:, 1], x, y) - log_q
    top = log_r.max()
    r = np.exp(log_r - top)
    log_ev = top + np.log(r.mean())
    weights = r / r.sum()
    ess = 1 / (weights**2).sum()
    return log_ev, weights @ draws, ess


def main():
    x, y = make_data()
    _, mean, _, log_ev = grid_truth(x, y)
    out = {}
    for inflate in (0.5, 1.0, 1.5):
        ev, m, ess = estimate(x, y, inflate)
        out[inflate] = (round(ev - log_ev, 4), round(float(np.abs(m - mean).max()), 4), round(ess))
    return out


if __name__ == "__main__":
    print(main())
