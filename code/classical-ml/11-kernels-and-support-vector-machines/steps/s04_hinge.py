import numpy as np


def clouds(n=200, gap=2.6, seed=0):
    """Two generated clouds, labelled -1 and +1. At this gap, they do not touch."""
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    X = rng.normal(0, 0.5, (n, 2)) + np.outer(y, [gap / 2, gap / 2])
    return X, y


def hinge_fit(X, y, C=1.0, steps=40000):
    """Subgradient descent on |w|^2 / 2 + C * sum(max(0, 1 - y(w.x + b))). Returns the average of the later steps."""
    w, b = np.zeros(X.shape[1]), 0.0
    w_sum, b_sum, count = np.zeros_like(w), 0.0, 0
    for t in range(1, steps + 1):
        rate = 0.1 / (C * len(y)) ** 0.5 / t**0.5
        wrong = y * (X @ w + b) < 1
        w = w - rate * (w - C * (y[wrong, None] * X[wrong]).sum(axis=0))
        b = b + rate * C * y[wrong].sum()
        if t > steps // 2:
            w_sum, b_sum, count = w_sum + w, b_sum + b, count + 1
    return w_sum / count, b_sum / count


if __name__ == "__main__":
    X, y = clouds()
    w, b = hinge_fit(X, y)
    print("w", np.round(w, 3), " b", round(b, 3))
    print(f"accuracy {np.mean(np.sign(X @ w + b) == y):.3f}  margin 2/|w| {2 / np.linalg.norm(w):.3f}")
    print(f"smallest y(w.x + b) {np.min(y * (X @ w + b)):.3f}")
