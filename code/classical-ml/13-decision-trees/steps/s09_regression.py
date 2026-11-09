import numpy as np


def best_cut(x, y):
    """The threshold on one column that most reduces the sum of squared errors."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    n = len(y)
    left_sum, left_sq = np.cumsum(ys)[:-1], np.cumsum(ys**2)[:-1]
    nl = np.arange(1, n)
    sse = (left_sq - left_sum**2 / nl) + ((ys**2).sum() - left_sq - (ys.sum() - left_sum) ** 2 / (n - nl))
    sse[xs[1:] == xs[:-1]] = np.inf
    i = int(np.argmin(sse))
    return (xs[i] + xs[i + 1]) / 2, float(((ys - ys.mean()) ** 2).sum() - sse[i])


def staircase(x, y, depth):
    if depth == 0 or len(y) < 4:
        return lambda q: np.full(len(q), y.mean())
    t, _ = best_cut(x, y)
    left, right = staircase(x[x <= t], y[x <= t], depth - 1), staircase(x[x > t], y[x > t], depth - 1)
    return lambda q: np.where(q <= t, left(q), right(q))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 6, 300)
    y = np.sin(x) + rng.normal(0, 0.2, 300)
    t, reduction = best_cut(x, y)
    print(f"first cut at x <= {t:.3f}, variance reduction {reduction / len(y):.3f} (total variance {y.var():.3f})")
    grid = np.linspace(0, 6, 7)
    print("at x =", grid.round(1).tolist())
    print("depth 3:", staircase(x, y, 3)(grid).round(2).tolist())
