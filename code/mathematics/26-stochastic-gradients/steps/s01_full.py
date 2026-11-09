"""A hundred thousand examples, and the full gradient: every step reads all of them."""
import numpy as np


def make_data(n=100_000, d=20, noise=0.5, seed=0):
    """Features with variances from 1 down to 0.1, so the Hessian has k = 10; y = X w_true + noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) * np.geomspace(1.0, np.sqrt(0.1), d)
    return x, x @ rng.normal(size=d) + noise * rng.normal(size=n)


def loss(x, y, w):
    return np.mean((x @ w - y) ** 2)


def gradient(x, y, w):
    return 2 * x.T @ (x @ w - y) / len(y)


def best_loss(x, y):
    return loss(x, y, np.linalg.lstsq(x, y, rcond=None)[0])


if __name__ == "__main__":
    x, y = make_data()
    best = best_loss(x, y)
    curvatures = np.linalg.eigvalsh(2 * x.T @ x / len(y))
    rate = 2 / (curvatures[0] + curvatures[-1])
    print(f"n = {len(y)}, d = {x.shape[1]}, best loss {best:.4f}, k = {curvatures[-1] / curvatures[0]:.2f}")
    w = np.zeros(x.shape[1])
    for t in range(33):
        if t in (0, 1, 2, 4, 8, 16, 32):
            print(f"after {t:>2} passes ({t * len(y):>9,} example gradients): excess loss {loss(x, y, w) - best:.2e}")
        w = w - rate * gradient(x, y, w)
