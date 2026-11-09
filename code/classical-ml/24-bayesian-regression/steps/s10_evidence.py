import numpy as np
from s05_predictive import features, make_data

GRID = np.exp(np.linspace(np.log(0.05), np.log(20), 61))  # standard deviations from 0.05 to 20


def log_evidence(Phi, y, noise, prior_sd):
    """log p(y): with the weights integrated out, y is Gaussian with covariance noise^2 I + prior_sd^2 Phi Phi^T."""
    C = noise**2 * np.eye(len(y)) + prior_sd**2 * Phi @ Phi.T
    L = np.linalg.cholesky(C)
    a = np.linalg.solve(L, y)
    return -0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)


def surface(x, y):
    """The log evidence on the grid: rows are noise levels, columns prior scales."""
    Phi = features(x)
    return np.array([[log_evidence(Phi, y, s, p) for p in GRID] for s in GRID])


if __name__ == "__main__":
    for n in (5, 50):
        x, y = make_data(n)
        E = surface(x, y)
        i, j = np.unravel_index(E.argmax(), E.shape)
        at_truth = log_evidence(features(x), y, 0.5, 1.0)
        print(f"n = {n:2d}: evidence highest at noise sd {GRID[i]:.2f}, prior sd {GRID[j]:.2f},"
              f" log evidence {E[i, j]:.2f}; at noise 0.50 and prior sd 1.00, {at_truth:.2f}")
