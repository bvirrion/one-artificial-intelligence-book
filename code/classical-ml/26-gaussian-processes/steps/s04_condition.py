import numpy as np


def rbf(a, b, length=1.0, scale=1.0):
    """The RBF kernel written with a length-scale: scale^2 exp(-(a - b)^2 / (2 length^2))."""
    return scale**2 * np.exp(-np.subtract.outer(a, b) ** 2 / (2 * length**2))


def draw(K, count, seed=0):
    """Functions from N(0, K): L z with K = L L^T and z standard normal."""
    L = np.linalg.cholesky(K)
    return L @ np.random.default_rng(seed).normal(size=(len(K), count))


def condition(x, y, x_new, kernel, jitter=1e-10):
    """The GP given exact values y at x: mean K_*^T K^-1 y, covariance K_** - K_*^T K^-1 K_*."""
    L = np.linalg.cholesky(kernel(x, x) + jitter * np.eye(len(x)))
    K_s = kernel(x, x_new)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    V = np.linalg.solve(L, K_s)
    return K_s.T @ alpha, kernel(x_new, x_new) - V.T @ V


if __name__ == "__main__":
    x, y = np.array([1.0, 3.0, 4.0, 7.5]), np.array([0.5, -0.4, 0.2, 1.1])
    at = np.array([1.0, 2.0, 5.5, 7.5, 10.0])
    mean, cov = condition(x, y, at, rbf)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    for a, m, s in zip(at, mean, sd, strict=True):
        print(f"x = {a:4.1f}: mean {m:6.3f}, sd {s:.3f}")
