import numpy as np


def fit_linear(X, y):
    """Least squares with an intercept: returns (b, w) for y ~ b + X w."""
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef[0], coef[1:]


def predict_linear(b, w, X):
    return b + X @ w
