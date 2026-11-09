import numpy as np
from s01_blobs import blobs, sigmoid


def log_loss(w, b, X, y):
    """Cross-entropy of the labels under the predicted probabilities."""
    p = sigmoid(X @ w + b)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


if __name__ == "__main__":
    X, y = blobs()
    print(f"loss at zero weights {log_loss(np.zeros(2), 0.0, X, y):.4f}, ln 2 = {np.log(2):.4f}")
    print(f"loss at weights by hand {log_loss(np.array([1.0, 1.0]), 0.0, X, y):.4f}")
