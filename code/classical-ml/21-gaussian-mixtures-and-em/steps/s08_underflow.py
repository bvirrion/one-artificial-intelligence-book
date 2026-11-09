import numpy as np
from s05_gmm import e_step


def log_gauss(X, mu, cov):
    """log N(x | mu, cov), never leaving the log domain."""
    L = np.linalg.cholesky(cov)
    m = np.linalg.solve(L, (X - mu).T)
    return -0.5 * (m**2).sum(0) - X.shape[1] / 2 * np.log(2 * np.pi) - np.log(np.diag(L)).sum()


def log_e_step(X, w, mu, cov):
    a = np.stack([np.log(w[k]) + log_gauss(X, mu[k], cov[k]) for k in range(len(w))], 1)
    top = a.max(1, keepdims=True)  # log-sum-exp: shift by the largest term before exponentiating
    log_total = top + np.log(np.exp(a - top).sum(1, keepdims=True))
    return np.exp(a - log_total), float(log_total.sum())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (200, 50)), rng.normal(1.5, 1, (200, 50))]  # generated: two groups in 50 dimensions
    w, mu, cov = np.array([0.5, 0.5]), X[[0, 399]], np.array([0.05 * np.eye(50)] * 2)  # narrow starting guesses
    with np.errstate(all="ignore"):
        r, ll = e_step(X, w, mu, cov)
    print(f"direct densities: {np.isnan(r).any(1).sum()} of {len(X)} rows of responsibilities are nan;"
          f" log-likelihood {ll:.1f}")
    r, ll = log_e_step(X, w, mu, cov)
    print(f"log domain: {np.isnan(r).any(1).sum()} nan rows; log-likelihood {ll:.1f};"
          f" rows given to the first component {int((r[:, 0] > 0.5).sum())}")
