import numpy as np
from iv_sigmoid import sigmoid


def fit_logreg_newton(X, y, lam, iters=50, tol=1e-10):
    """Newton's method on mean log-loss + lam/2 |w|^2; the intercept,
    column 0 of A, is not penalised. Returns (b, w, iterations)."""
    A = np.column_stack([np.ones(len(X)), X])
    n, d = A.shape
    P = lam * np.eye(d)
    P[0, 0] = 0.0
    beta = np.zeros(d)
    it = 0
    while it < iters:
        it += 1
        p = sigmoid(A @ beta)
        g = A.T @ (p - y) / n + P @ beta
        H = (A * (p * (1 - p))[:, None]).T @ A / n + P  # weights p(1 - p) per row
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < tol:
            break
    return beta[0], beta[1:], it
