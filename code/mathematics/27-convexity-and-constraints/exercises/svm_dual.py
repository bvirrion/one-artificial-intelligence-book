import numpy as np

rng = np.random.default_rng(7)
x = np.vstack([rng.normal([2, 2], 0.7, (10, 2)), rng.normal([-2, -1], 0.7, (10, 2))])
y = np.array([1.0] * 10 + [-1.0] * 10)
K = (y[:, None] * x) @ (y[:, None] * x).T          # K_ij = y_i y_j x_i . x_j


def dual(mu):
    return mu.sum() - 0.5 * mu @ K @ mu


mu, rate = np.zeros(20), 1 / np.linalg.eigvalsh(K)[-1]
for _ in range(200_000):
    mu = np.maximum(mu + rate * (1 - K @ mu), 0)   # projected ascent: the only constraint is mu >= 0
w = (mu * y) @ x
support = np.nonzero(mu > 1e-6)[0]
margins = y * (x @ w)
print(f"support vectors (mu > 0): {support.tolist()}, mu = {np.round(mu[support], 4)}")
print(f"w = {np.round(w, 4)}; smallest margin {margins.min():.4f}; margins of the support vectors "
      f"{np.round(margins[support], 4)}")
print(f"primal 0.5 |w|^2 = {0.5 * w @ w:.6f}; dual value {dual(mu):.6f}")
