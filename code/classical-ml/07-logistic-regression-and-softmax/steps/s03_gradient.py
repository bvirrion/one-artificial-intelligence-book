import numpy as np
from s01_blobs import blobs, sigmoid
from s02_loss import log_loss


def gradient(w, b, X, y):
    error = sigmoid(X @ w + b) - y
    return X.T @ error / len(y), error.mean()


if __name__ == "__main__":
    X, y = blobs()
    w, b = np.array([0.5, -0.3]), 0.1
    g, gb = gradient(w, b, X, y)
    h = 1e-6
    numeric = [(log_loss(w + h * e, b, X, y) - log_loss(w - h * e, b, X, y)) / (2 * h) for e in np.eye(2)]
    print("analytic", np.round(g, 8))
    print("numeric ", np.round(numeric, 8))
    numeric_b = (log_loss(w, b + h, X, y) - log_loss(w, b - h, X, y)) / (2 * h)
    print(f"intercept: analytic {gb:.8f}, numeric {numeric_b:.8f}")
