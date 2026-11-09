import numpy as np
from s01_one_tree import table
from s03_bagging import bag, vote


def strength_and_correlation(fitted, X, y):
    """Two classes: raw margin 2 I(h = y) - 1 per tree and row; strength is its mean over trees and rows,
    and the mean correlation weights each pair of trees by their standard deviations, as in the paper."""
    raw = np.array([2.0 * (tree.predict(X) == y) - 1 for tree in fitted])
    s = raw.mean()
    cov = np.cov(raw)
    sd = np.sqrt(np.diag(cov))
    pairs = np.triu_indices(len(fitted), 1)
    rho = cov[pairs].sum() / np.outer(sd, sd)[pairs].sum()
    return s, rho


Xa, Xb, ya, yb = table()
print("columns tried  strength  correlation  bound  forest error")
for m in (1, 4, 20):
    fitted, _ = bag(Xa, ya, 100, max_features=m)
    s, rho = strength_and_correlation(fitted, Xb, yb)
    error = np.mean((vote(fitted, Xb) > 0.5) != yb)
    print(f"{m:13d} {s:9.3f} {rho:12.3f} {rho * (1 - s**2) / s**2:6.2f} {error:13.3f}")
