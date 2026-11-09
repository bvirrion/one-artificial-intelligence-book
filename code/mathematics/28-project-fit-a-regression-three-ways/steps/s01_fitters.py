"""Two exact fitters for least squares, and a scorer: how many digits of a certified answer does a fit get right?"""
import numpy as np


def fit_normal(x, y):
    """Solve the normal equations X^T X b = X^T y."""
    return np.linalg.solve(x.T @ x, x.T @ y)


def fit_svd(x, y, rcond=1e-15):
    """b = V diag(1/s) U^T y, dropping singular values below rcond times the largest."""
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    keep = s > rcond * s[0]
    return vt[keep].T @ ((u[:, keep].T @ y) / s[keep])


def digits(estimate, certified):
    """Correct significant digits of the worst coefficient: -log10 of the largest relative error."""
    error = np.max(np.abs(np.asarray(estimate) - certified) / np.abs(certified))
    return -np.log10(max(error, 1e-17))


if __name__ == "__main__":
    certified = np.array([1.0, -2.0, 0.5])
    for estimate in ([1.0, -2.0, 0.5], [1.000001, -2.0, 0.5], [1.0, -2.0, 0.6], [1.0, 2.0, 0.5]):
        print(f"{estimate}: {digits(estimate, certified):.2f} digits")
