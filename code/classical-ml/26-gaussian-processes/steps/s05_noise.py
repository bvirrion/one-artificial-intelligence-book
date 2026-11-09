import numpy as np


def rbf(a, b, length=1.0, scale=1.0):
    """The RBF kernel written with a length-scale: scale^2 exp(-(a - b)^2 / (2 length^2))."""
    return scale**2 * np.exp(-np.subtract.outer(a, b) ** 2 / (2 * length**2))


def draw(K, count, seed=0):
    """Functions from N(0, K): L z with K = L L^T and z standard normal."""
    L = np.linalg.cholesky(K)
    return L @ np.random.default_rng(seed).normal(size=(len(K), count))


def condition(x, y, x_new, kernel, noise=0.0, jitter=1e-10):
    """The GP given y = f(x) + noise: mean K_*^T (K + s^2 I)^-1 y, covariance K_** - K_*^T (K + s^2 I)^-1 K_*."""
    L = np.linalg.cholesky(kernel(x, x) + (noise**2 + jitter) * np.eye(len(x)))
    K_s = kernel(x, x_new)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    V = np.linalg.solve(L, K_s)
    return K_s.T @ alpha, kernel(x_new, x_new) - V.T @ V


def sample(n=12, noise=0.3, seed=1):
    """Generated: n points of sin(x) on [0, 10], with Gaussian noise."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 10, n))
    return x, np.sin(x) + noise * rng.normal(size=n)


if __name__ == "__main__":
    x, y = sample()
    at = np.array([x[0], 5.0, 9.0, 12.0])
    mean, cov = condition(x, y, at, rbf, noise=0.3)
    sd_f = np.sqrt(np.diag(cov))
    print("12 noisy points of sin(x), noise sd 0.3; RBF with length-scale 1")
    for a, m, s in zip(at, mean, sd_f, strict=True):
        print(f"x = {a:5.2f}: mean {m:6.3f} (sin {np.sin(a):6.3f}), sd of f {s:.3f}, of a new y {np.hypot(s, 0.3):.3f}")
