import numpy as np
from s01_explode import powers, sample


def lasso_subgradient(X, y, strength, rate=0.05, steps=20000):
    """Subgradient descent on the mean squared error over 2 plus strength times the sum of absolute values."""
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        w -= rate * (Xc.T @ (Xc @ w - yc) / len(y) + strength * np.sign(w))
    return w


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x, y = sample(40, rng)
    X = powers(x)
    X = X / X.std(axis=0)
    w = lasso_subgradient(X, y, 0.02)
    print("coefficients", np.round(w, 3))
    print("exactly zero:", int(np.sum(w == 0)), " below 0.01:", int(np.sum(np.abs(w) < 0.01)))
