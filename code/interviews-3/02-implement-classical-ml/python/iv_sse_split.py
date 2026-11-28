import numpy as np


def best_sse_split(X, y, min_leaf=1):
    """(feature, threshold) that most reduces the summed squared error of y,
    with at least min_leaf rows a side; None if no split is allowed or useful."""
    n = len(y)
    best, best_f, best_t = np.inf, None, None
    nl = np.arange(1, n)
    for f in range(X.shape[1]):
        order = np.argsort(X[:, f], kind="stable")
        xs, ys = X[order, f], y[order]
        s, s2 = np.cumsum(ys)[:-1], np.cumsum(ys * ys)[:-1]
        sse = s2 - s * s / nl + (ys @ ys - s2) - (ys.sum() - s) ** 2 / (n - nl)
        sse[(xs[1:] == xs[:-1]) | (nl < min_leaf) | (n - nl < min_leaf)] = np.inf
        if len(sse) and sse.min() < best:
            i = int(sse.argmin())
            best, best_f, best_t = sse[i], f, (xs[i] + xs[i + 1]) / 2
    if best_f is None or best >= ((y - y.mean()) ** 2).sum():
        return None
    return best_f, best_t
