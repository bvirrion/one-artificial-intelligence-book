import numpy as np
from s01_lloyd import blobs
from s06_gallery import kmeans
from sklearn.metrics import silhouette_score


def silhouette(X, labels):
    """Mean over points of (b - a) / max(a, b): a = mean distance inside its cluster, b = to the nearest other one."""
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    ks = np.unique(labels)
    s = np.zeros(len(X))
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() == 1:
            continue  # a point alone in its cluster scores 0
        a = d[i, own].sum() / (own.sum() - 1)  # leave the point itself out
        b = min(d[i, labels == k].mean() for k in ks if k != labels[i])
        s[i] = (b - a) / max(a, b)
    return float(s.mean())


if __name__ == "__main__":
    X, _ = blobs()
    print(" k   ours     scikit-learn")
    for k in range(2, 7):
        labels = kmeans(X, k)[1]
        print(f"{k:2d}  {silhouette(X, labels):.4f}   {silhouette_score(X, labels):.4f}")
