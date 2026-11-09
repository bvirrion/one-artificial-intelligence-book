import numpy as np
from s05_gmm import e_step, groups, m_step

X, _ = groups()
X = np.r_[X, [[8.0, -3.0]]]  # one stray reading, far from every group
w, mu, cov = (np.array([0.5, 0.3, 0.2]), np.array([[0.0, 0.0], [3.0, 3.0], [8.0, -3.0]]),
              np.array([np.eye(2), np.eye(2), 0.1 * np.eye(2)]))  # a third component put on the stray point
for step in range(3):
    r, ll = e_step(X, w, mu, cov)
    print(f"E step {step}: log-likelihood {ll:.2f}; component 2 is responsible for {r[:, 2].sum():.4f} points")
    w, mu, cov = m_step(X, r)
    print(f"M step {step}: component 2 covariance {np.round(cov[2], 6).tolist()}")
