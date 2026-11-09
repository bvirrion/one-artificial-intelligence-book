import numpy as np
from s05_gmm import fit, groups

X, _ = groups()
X = np.r_[X, [[8.0, -3.0]]]
start = (np.array([0.5, 0.3, 0.2]), np.array([[0.0, 0.0], [3.0, 3.0], [8.0, -3.0]]),
         np.array([np.eye(2), np.eye(2), 0.1 * np.eye(2)]))
for floor in (1e-1, 1e-3, 1e-6):
    (w, mu, cov), r, history = fit(X, 3, start=start, floor=floor)
    print(f"floor {floor:g}: {len(history)} iterations, log-likelihood {history[-1]:.2f},"
          f" component 2 holds {r[:, 2].sum():.2f} points at {np.round(mu[2], 2).tolist()}")
(w, mu, cov), r, history = fit(X, 3, seed=0, floor=1e-6)
print(f"floor 1e-06 from random starting points: log-likelihood {history[-1]:.2f}, the largest responsibility"
      f" of the stray point {r[-1].max():.3f}, component weights {np.round(np.sort(w), 3).tolist()}")
