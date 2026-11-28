import numpy as np


def silhouette(X, labels, chunk=1024):
    """Silhouette of every row, with chunk x n distances in memory at a time.
    A row alone in its cluster gets 0."""
    k = int(labels.max()) + 1
    size = np.bincount(labels, minlength=k).astype(float)
    onehot = np.eye(k)[labels]  # (n, k): sums distances per cluster by a product
    sq = (X * X).sum(1)
    s = np.zeros(len(X))
    for lo in range(0, len(X), chunk):
        Q, own = X[lo : lo + chunk], labels[lo : lo + chunk]
        r = np.arange(len(Q))
        D = np.sqrt(np.maximum(sq[lo : lo + chunk, None] - 2 * Q @ X.T + sq, 0.0))
        D[r, lo + r] = 0.0  # the expansion leaves a rounding residue on the diagonal
        sums = D @ onehot
        a = sums[r, own] / np.maximum(size[own] - 1, 1)  # own cluster, self excluded
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = sums / size
        mean[:, size == 0] = np.inf
        mean[r, own] = np.inf
        b = mean.min(1)  # nearest other cluster
        top = np.maximum(a, b)
        ok = (size[own] > 1) & (top > 0)
        s[lo : lo + chunk] = np.where(ok, (b - a) / np.where(ok, top, 1.0), 0.0)
    return s
