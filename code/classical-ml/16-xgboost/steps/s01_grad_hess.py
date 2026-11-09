import numpy as np


def grad_hess(y, margin):
    """Log-loss of labels y in {0, 1} at raw margins: first and second derivative per row."""
    p = 1 / (1 + np.exp(-margin))
    return p - y, p * (1 - p)


def log_loss(y, margin):
    return np.logaddexp(0, margin) - y * margin


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5).astype(float)
    m = rng.normal(size=5)
    g, h = grad_hess(y, m)
    step = 1e-4
    g_num = (log_loss(y, m + step) - log_loss(y, m - step)) / (2 * step)
    h_num = (log_loss(y, m + step) - 2 * log_loss(y, m) + log_loss(y, m - step)) / step**2
    print("labels       ", y.astype(int).tolist())
    print("g by formula ", g.round(6).tolist())
    print("g numerically", g_num.round(6).tolist())
    print("h by formula ", h.round(6).tolist())
    print("h numerically", h_num.round(6).tolist())
