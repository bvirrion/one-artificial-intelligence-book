import numpy as np
from iv_sigmoid import sigmoid


def fit_logreg_gd(X, y, lam, lr=0.5, steps=20_000, tol=1e-9):
    """Gradient descent on mean log-loss + lam/2 |w|^2 (b not penalised)."""
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    step = 0
    while step < steps:
        step += 1
        r = sigmoid(X @ w + b) - y  # the loss's derivative in each logit
        gw = X.T @ r / n + lam * w
        gb = r.mean()
        w -= lr * gw
        b -= lr * gb
        if np.sqrt(gw @ gw + gb * gb) < tol:
            break
    return w, b, step
