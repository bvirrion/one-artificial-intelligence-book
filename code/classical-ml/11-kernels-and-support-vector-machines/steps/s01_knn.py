import numpy as np
from sklearn.datasets import make_moons


def moons(n=400, noise=0.25, seed=0):
    """Two generated half-moons, half for fitting and half for scoring."""
    X, y = make_moons(2 * n, noise=noise, random_state=seed)
    return X[:n], y[:n], X[n:], y[n:]


def knn_predict(X, y, query, k):
    """A majority vote among the k rows closest in plain distance."""
    gaps = ((query[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argpartition(gaps, k - 1, axis=1)[:, :k]
    return (y[nearest].mean(axis=1) > 0.5).astype(int)


if __name__ == "__main__":
    X, y, Xt, yt = moons()
    print("k   train   test")
    for k in (1, 15):
        print(f"{k:2d}  {np.mean(knn_predict(X, y, X, k) == y):.3f}   {np.mean(knn_predict(X, y, Xt, k) == yt):.3f}")
