import numpy as np
from sklearn.datasets import load_breast_cancer


def score(G, H, lam=1.0):
    return G * G / (H + lam)


def bin_edges(x, bins):
    """Cut points at quantiles: each bin holds about the same number of rows."""
    return np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))


def best_from_histogram(x, g, h, edges):
    """Sum g and h per bin once, then sweep the bins: the split search never touches a row again."""
    b = np.searchsorted(edges, x, side="right")
    G = np.bincount(b, g, len(edges) + 1)
    H = np.bincount(b, h, len(edges) + 1)
    GL, HL = np.cumsum(G)[:-1], np.cumsum(H)[:-1]
    gains = score(GL, HL) + score(g.sum() - GL, h.sum() - HL) - score(g.sum(), h.sum())
    k = int(np.argmax(gains))
    return float(gains[k]), float(edges[k])


def best_exact(x, g, h):
    order = np.argsort(x)
    xs, GL, HL = x[order], np.cumsum(g[order])[:-1], np.cumsum(h[order])[:-1]
    gains = score(GL, HL) + score(g.sum() - GL, h.sum() - HL) - score(g.sum(), h.sum())
    gains[xs[:-1] == xs[1:]] = -np.inf
    k = int(np.argmax(gains))
    return float(gains[k]), float((xs[k] + xs[k + 1]) / 2)


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    g, h = 0.5 - y, np.full(len(y), 0.25)  # the first round, from probability one half
    for j, name in ((0, "mean radius"), (27, "worst concave points")):
        print(f"{name}: exact gain {best_exact(X[:, j], g, h)[0]:.2f} at {best_exact(X[:, j], g, h)[1]:.4g}"
              f" over {len(np.unique(X[:, j]))} distinct values")
        for bins in (255, 63, 15, 4):
            gain, cut = best_from_histogram(X[:, j], g, h, bin_edges(X[:, j], bins))
            print(f"    {bins:3d} bins: gain {gain:.2f} at {cut:.4g}")
