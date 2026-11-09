"""Exercise 2: a gradient check catches a gradient without the division by n, or with the wrong sign."""
import common  # noqa: F401
import numpy as np
from s01_blobs import blobs, sigmoid
from s02_loss import log_loss
from s03_gradient import gradient


def check(grad):
    X, y = blobs()
    w, b = np.array([0.5, -0.3]), 0.1
    h = 1e-6
    numeric = np.array([(log_loss(w + h * e, b, X, y) - log_loss(w - h * e, b, X, y)) / (2 * h) for e in np.eye(2)])
    return float(np.abs(grad(w, b, X, y)[0] - numeric).max())


def no_division(w, b, X, y):
    error = sigmoid(X @ w + b) - y
    return X.T @ error, error.mean()


def flipped(w, b, X, y):
    error = y - sigmoid(X @ w + b)
    return X.T @ error / len(y), error.mean()


def main():
    return check(gradient), check(no_division), check(flipped)


if __name__ == "__main__":
    good, a, c = main()
    print(f"right {good:.2e}; no division {a:.2f}; flipped {c:.2f}")
