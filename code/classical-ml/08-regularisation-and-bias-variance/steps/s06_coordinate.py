import numpy as np
from s01_explode import powers, sample


def soft(a, t):
    return np.sign(a) * max(abs(a) - t, 0.0)


def lasso(X, y, strength, sweeps=2000, tol=1e-10):
    """Coordinate descent: each coefficient in turn gets its exact one-dimensional minimum."""
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    n = len(y)
    squares = np.sum(Xc**2, axis=0) / n
    w, residual = np.zeros(X.shape[1]), yc.copy()
    sweep, largest = 0, np.inf
    while sweep < sweeps and largest >= tol:
        sweep, largest = sweep + 1, 0.0
        for j in range(X.shape[1]):
            old = w[j]
            residual += Xc[:, j] * old
            w[j] = soft(Xc[:, j] @ residual / n, strength) / squares[j]
            residual -= Xc[:, j] * w[j]
            largest = max(largest, abs(w[j] - old))
    return w, y.mean() - X.mean(axis=0) @ w, sweep


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x, y = sample(40, rng)
    X = powers(x)
    X = X / X.std(axis=0)
    w, b, sweeps = lasso(X, y, 0.02)
    print("coefficients", np.round(w, 3))
    print("exactly zero:", int(np.sum(w == 0)), " sweeps:", sweeps)
