import numpy as np
from s05_gmm import groups, m_step
from s08_underflow import log_e_step
from s11_elbo import elbo

if __name__ == "__main__":
    X, _ = groups()
    w, mu, cov = np.full(3, 1 / 3), X[[0, 1, 2]], np.array([np.eye(2)] * 3)
    q, _ = log_e_step(X, w, mu, cov)
    print("iteration  after M: bound, log-likelihood   after E: bound, gap")
    for t in range(1, 6):
        w, mu, cov = m_step(X, q)
        r, ll = log_e_step(X, w, mu, cov)
        before = elbo(X, q, w, mu, cov)  # the old q with the new parameters
        q = r
        after = elbo(X, q, w, mu, cov)
        print(f"{t:9d}  {before:10.3f} {ll:10.3f}          {after:10.3f} {ll - after:9.1e}")
