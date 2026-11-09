import numpy as np
from s05_gmm import groups
from s08_underflow import log_e_step, log_gauss


def elbo(X, q, w, mu, cov):
    """sum_i sum_k q_ik (log w_k + log N(x_i | k) - log q_ik): a lower bound on the log-likelihood for any q."""
    a = np.stack([np.log(w[k]) + log_gauss(X, mu[k], cov[k]) for k in range(len(w))], 1)
    return float((q * (a - np.log(np.clip(q, 1e-300, None)))).sum())


def gap(q, r):
    """sum_i KL(q_i || r_i), with r the posterior over components."""
    return float((q * (np.log(np.clip(q, 1e-300, None)) - np.log(np.clip(r, 1e-300, None)))).sum())


if __name__ == "__main__":
    X, _ = groups()
    w, mu, cov = np.full(3, 1 / 3), X[[0, 1, 2]], np.array([np.eye(2)] * 3)
    r, ll = log_e_step(X, w, mu, cov)
    rng = np.random.default_rng(0)
    for name, q in (("uniform q", np.full_like(r, 1 / 3)), ("random q", rng.dirichlet(np.ones(3), len(X))),
                    ("q = posterior", r)):
        b, g = elbo(X, q, w, mu, cov), gap(q, r)
        print(f"{name:14s} bound {b:10.4f} + gap {g:9.4f} = {b + g:10.4f}; log-likelihood {ll:10.4f}")
