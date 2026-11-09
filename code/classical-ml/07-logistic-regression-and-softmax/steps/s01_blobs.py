import numpy as np


def blobs(n=200, seed=0):
    """Two generated clouds in the plane: a class is its cloud's number."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, 2)) + np.where(y[:, None] == 1, [1.5, 1.0], [-1.5, -1.0])
    return X, y


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


if __name__ == "__main__":
    X, y = blobs()
    w, b = np.array([0.5, -0.3]), 0.1
    p = sigmoid(X @ w + b)
    print("first probabilities", np.round(p[:4], 3))
    print("labels             ", y[:4])
