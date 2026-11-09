import time

import numpy as np
from s05_noise import rbf

NOISE = 0.3


def make(n, seed=0):
    """Generated: n inputs on [0, 50], y = sin(x) + 0.5 sin(x / 3) + noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 50, n)
    return x, np.sin(x) + 0.5 * np.sin(x / 3) + NOISE * rng.normal(size=n)


def exact(x, y, x_new):
    L = np.linalg.cholesky(rbf(x, x) + NOISE**2 * np.eye(len(x)))
    return rbf(x, x_new).T @ np.linalg.solve(L.T, np.linalg.solve(L, y))


def inducing(x, y, z, x_new):
    """Predictive mean through m inducing points z: K_*m (s^2 K_mm + K_mn K_nm)^-1 K_mn y, cost n m^2."""
    K_mn = rbf(z, x)
    A = NOISE**2 * rbf(z, z) + K_mn @ K_mn.T + 1e-8 * np.eye(len(z))
    return rbf(z, x_new).T @ np.linalg.solve(A, K_mn @ y)


def timed(f, *args):
    start = time.perf_counter()
    out = f(*args)
    return out, time.perf_counter() - start


if __name__ == "__main__":
    x, y = make(4000)
    x_new = np.linspace(0, 50, 500)
    truth = np.sin(x_new) + 0.5 * np.sin(x_new / 3)
    full, t_full = timed(exact, x, y, x_new)
    err = lambda m: np.sqrt(np.mean((m - truth) ** 2))  # noqa: E731
    print(f"exact, n = 4000: error {err(full):.4f}, {t_full:.2f} s")
    rng = np.random.default_rng(1)
    for m in (25, 50, 100, 200, 400):
        keep = rng.choice(4000, m, replace=False)
        sub, t_sub = timed(exact, x[keep], y[keep], x_new)
        ind, t_ind = timed(inducing, x, y, np.linspace(0, 50, m), x_new)
        print(f"m = {m:3d}: subset of data error {err(sub):.4f} in {t_sub:.3f} s;"
              f" inducing points error {err(ind):.4f} in {t_ind:.3f} s")
