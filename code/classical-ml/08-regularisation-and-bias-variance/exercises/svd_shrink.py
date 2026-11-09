"""Exercises 1 and 3 and 4: ridge in the singular directions; the limit at zero; effective degrees of freedom."""
import common  # noqa: F401
import numpy as np
from s01_explode import mse, powers, sample
from s02_ridge import ridge
from s07_wide import wide_table


def shrink_check():
    rng = np.random.default_rng(0)
    x, y = sample(20, rng)
    X = powers(x, 6)
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    u, d, vt = np.linalg.svd(Xc, full_matrices=False)
    strength = 0.1
    by_svd = vt.T @ (d / (d**2 + strength) * (u.T @ yc))
    return float(np.abs(by_svd - ridge(X, y, strength)[0]).max()), d, d**2 / (d**2 + strength)


def min_norm():
    X, y, _, _ = wide_table()
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    limit = np.linalg.pinv(Xc) @ yc
    gaps = [(s, float(np.abs(ridge(X, y, s)[0] - limit).max())) for s in (1.0, 0.01, 1e-4)]
    return int(np.linalg.matrix_rank(Xc)), gaps, float(np.mean((Xc @ limit - yc) ** 2))


def degrees_of_freedom():
    rng = np.random.default_rng(0)
    x, y = sample(20, rng)
    x_new, y_new = sample(1000, rng)
    X, X_new = powers(x), powers(x_new)
    scale = X.std(axis=0)
    d = np.linalg.svd((X - X.mean(axis=0)) / scale, compute_uv=False)
    rows = []
    for strength in (1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        w, b = ridge(X / scale, y, strength)
        rows.append((strength, float(np.sum(d**2 / (d**2 + strength))), float(mse(w, b, X_new / scale, y_new))))
    return rows


if __name__ == "__main__":
    gap, d, factor = shrink_check()
    print(f"svd against normal equations: {gap:.2e}")
    print("singular values", np.round(d, 4))
    print("shrink factors ", np.round(factor, 4))
    print(min_norm())
    for s, df, test in degrees_of_freedom():
        print(f"strength {s:8.0e}  df {df:6.2f}  test {test:.4f}")
