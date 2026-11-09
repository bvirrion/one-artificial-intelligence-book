import numpy as np
from sklearn.datasets import load_breast_cancer


def naive_split(X, y):
    """Try every midpoint and recount both sides from scratch: count the row visits."""
    best, visits = (0.0, None, None), 0
    parent = 1 - np.mean(y) ** 2 - (1 - np.mean(y)) ** 2
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        for t in (values[1:] + values[:-1]) / 2:
            go = X[:, j] <= t
            visits += len(y)
            p, q = y[go].mean(), y[~go].mean()
            impurity = go.mean() * 2 * p * (1 - p) + (1 - go.mean()) * 2 * q * (1 - q)
            if parent - impurity > best[0] + 1e-12:
                best = (parent - impurity, j, t)
    return best, visits


def sorted_split(X, y):
    """One sort per column, then one pass of running counts: n log2 n + n row visits per column."""
    n, d = X.shape
    best = (0.0, None, None)
    parent = 1 - np.mean(y) ** 2 - (1 - np.mean(y)) ** 2
    for j in range(d):
        order = np.argsort(X[:, j], kind="stable")
        xs, ones = X[order, j], np.cumsum(y[order])[:-1]
        nl = np.arange(1, n)
        p, q = ones / nl, (y.sum() - ones) / (n - nl)
        impurity = nl / n * 2 * p * (1 - p) + (n - nl) / n * 2 * q * (1 - q)
        impurity[xs[1:] == xs[:-1]] = np.inf
        i = int(np.argmin(impurity))
        if parent - impurity[i] > best[0] + 1e-12:
            best = (parent - impurity[i], j, (xs[i] + xs[i + 1]) / 2)
    return best, int(d * (n * np.log2(n) + n))


X, y = load_breast_cancer(return_X_y=True)
print("  rows   naive visits   sorted visits   ratio  same split")
for n in (50, 100, 200, 400):
    (g1, j1, t1), naive = naive_split(X[:n], y[:n])
    (g2, j2, t2), fast = sorted_split(X[:n], y[:n])
    print(f"{n:6d} {naive:14,d} {fast:15,d} {naive / fast:7.1f}  {j1 == j2 and np.isclose(t1, t2)}")
