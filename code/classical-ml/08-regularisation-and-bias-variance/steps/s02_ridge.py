import numpy as np
from s01_explode import least_squares, mse, powers, sample


def ridge(X, y, strength):
    """Centre first, so the intercept is not penalised, then solve the penalised normal equations."""
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    w = np.linalg.solve(Xc.T @ Xc + strength * np.eye(X.shape[1]), Xc.T @ yc)
    return w, y.mean() - X.mean(axis=0) @ w


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x, y = sample(20, rng)
    x_new, y_new = sample(1000, rng)
    X, X_new = powers(x), powers(x_new)
    print("strength   largest  training      test")
    for strength in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0):
        w, b = ridge(X, y, strength) if strength else least_squares(X, y)
        print(f"{strength:8.0e} {np.abs(w).max():9.1f} {mse(w, b, X, y):9.4f} {mse(w, b, X_new, y_new):9.4f}")
