"""Exercise 5: a rough function, |sin x| sampled with noise; RBF against Matern 3/2, each with its best length-scale."""
import numpy as np
from s05_noise import rbf
from s09_kernels import matern32
from scipy.optimize import minimize_scalar


def evidence(K, y):
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)


def main():
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 10, 60))
    y = np.abs(np.sin(x)) - 0.6 + 0.05 * rng.normal(size=60)
    grid = np.linspace(0.1, 9.9, 393)
    out = {}
    for name, k in (("RBF", rbf), ("Matern 3/2", matern32)):
        def neg(v, k=k):
            return -evidence(k(x, x, np.exp(v)) + 0.05**2 * np.eye(60), y)
        v = minimize_scalar(neg, bounds=(np.log(0.05), np.log(10)), method="bounded").x
        ell = np.exp(v)
        K = k(x, x, ell) + 0.05**2 * np.eye(60)
        mean = k(x, grid, ell).T @ np.linalg.solve(K, y)
        error = np.sqrt(np.mean((mean - np.abs(np.sin(grid)) + 0.6) ** 2))
        out[name] = (round(ell, 3), round(-neg(v), 2), round(error, 4))
    return out


if __name__ == "__main__":
    print(main())
