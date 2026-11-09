import numpy as np


def sample(n, rng):
    x = rng.uniform(0, 1, n)
    return x, np.sin(2 * np.pi * x) + rng.normal(0, 0.25, n)


def powers(x, degree=12):
    """Columns t, t^2, ..., t^degree for t on [-1, 1]; the intercept stays out of the matrix."""
    t = 2 * x - 1
    return np.column_stack([t**k for k in range(1, degree + 1)])


def predict(w, b, X):
    return X @ w + b


def mse(w, b, X, y):
    return np.mean((predict(w, b, X) - y) ** 2)


def least_squares(X, y):
    w = np.linalg.lstsq(X - X.mean(axis=0), y - y.mean(), rcond=None)[0]
    return w, y.mean() - X.mean(axis=0) @ w


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x, y = sample(20, rng)
    x_new, y_new = sample(1000, rng)
    X, X_new = powers(x), powers(x_new)
    w, b = least_squares(X, y)
    print(f"largest coefficient {np.abs(w).max():.0f}")
    print(f"training error {mse(w, b, X, y):.4f}  test error {mse(w, b, X_new, y_new):.4f}")
