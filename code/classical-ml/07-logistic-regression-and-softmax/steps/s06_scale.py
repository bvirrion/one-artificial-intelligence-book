import warnings

import numpy as np
from s02_loss import log_loss
from s03_gradient import gradient
from s04_descent import descend
from sklearn.datasets import load_breast_cancer


def table():
    data = load_breast_cancer()
    X, y = data.data, data.target
    order = np.random.default_rng(0).permutation(len(y))
    return X[order[:400]], y[order[:400]], X[order[400:]], y[order[400:]]


def standardise(train, test):
    """Mean and scale come from the training part alone."""
    mean, scale = train.mean(axis=0), train.std(axis=0)
    return (train - mean) / scale, (test - mean) / scale


def steps_to(X, y, target, rate, limit=20000):
    w, b = np.zeros(X.shape[1]), 0.0
    for step in range(1, limit + 1):
        g, gb = gradient(w, b, X, y)
        w, b = w - rate * g, b - rate * gb
        if log_loss(w, b, X, y) < target:
            return step
    return None


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    X_raw, y, X_new_raw, y_new = table()
    X, X_new = standardise(X_raw, X_new_raw)
    w, b = descend(X, y, rate=0.5, steps=50)
    accuracy = np.mean((X_new @ w + b > 0) == y_new)
    print(f"scaled, 50 steps: loss {log_loss(w, b, X, y):.4f}  test accuracy {accuracy:.3f}")
    print(f"condition number of X: raw {np.linalg.cond(X_raw):.0f}, scaled {np.linalg.cond(X):.0f}")
    print(f"steps to loss 0.15: scaled {steps_to(X, y, 0.15, 0.5)}, raw at rate 1e-6 {steps_to(X_raw, y, 0.15, 1e-6)}")
