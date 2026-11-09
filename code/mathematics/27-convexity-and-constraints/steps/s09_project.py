"""Mixture weights: a probability vector fitted by gradient descent, with and without projection."""
import numpy as np
from scipy.optimize import minimize


def project_to_simplex(v):
    """The nearest probability vector: p_i = max(v_i - tau, 0), with tau chosen so the p_i add to 1."""
    u = np.sort(v)[::-1]
    cumulative = np.cumsum(u) - 1
    rho = np.nonzero(u - cumulative / np.arange(1, len(v) + 1) > 0)[0][-1]
    return np.maximum(v - cumulative[rho] / (rho + 1), 0)


rng = np.random.default_rng(9)
M = rng.dirichlet(np.ones(6), size=4).T          # four distributions over six bins, as columns
m = M @ np.array([0.5, 0.3, 0.2, 0.0]) + rng.normal(0, 0.01, 6)


def loss(p):
    return np.sum((M @ p - m) ** 2)


def grad(p):
    return 2 * M.T @ (M @ p - m)


if __name__ == "__main__":
    plain, projected = np.full(4, 0.25), np.full(4, 0.25)
    for _ in range(20_000):
        plain = plain - 0.5 * grad(plain)
        projected = project_to_simplex(projected - 0.5 * grad(projected))
    print(f"gradient descent:  p = {np.round(plain, 4)}, sum {plain.sum():.4f}, loss {loss(plain):.2e}")
    print(f"projected descent: p = {np.round(projected, 4)}, sum {projected.sum():.4f}, loss {loss(projected):.2e}")
    result = minimize(loss, np.full(4, 0.25), bounds=[(0, 1)] * 4,
                      constraints={"type": "eq", "fun": lambda p: p.sum() - 1}, options={"ftol": 1e-14})
    print(f"scipy.optimize.minimize: p = {np.round(result.x, 4)}, loss {result.fun:.2e}")
