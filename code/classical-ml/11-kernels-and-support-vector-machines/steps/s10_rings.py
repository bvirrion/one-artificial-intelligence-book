import numpy as np
from s05_smo_core import smo
from sklearn.datasets import make_circles


def rings(n=300, noise=0.08, seed=0):
    X, y = make_circles(2 * n, factor=0.45, noise=noise, random_state=seed)
    y = 2.0 * y - 1
    return X[:n], y[:n], X[n:], y[n:]


def rbf(A, B, gamma):
    return np.exp(-gamma * ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))


def decision(alpha, b, y, K_query_train):
    return K_query_train @ (alpha * y) + b


if __name__ == "__main__":
    X, y, Xt, yt = rings()
    for name, kernel in (("linear", lambda A, B: A @ B.T), ("rbf", lambda A, B: rbf(A, B, 2.0))):
        alpha, b, sweeps = smo(kernel(X, X), y, C=1.0)
        train = np.mean(np.sign(decision(alpha, b, y, kernel(X, X))) == y)
        test = np.mean(np.sign(decision(alpha, b, y, kernel(Xt, X))) == yt)
        count = int((alpha > 1e-6).sum())
        print(f"{name:7s} sweeps {sweeps:3d}  support {count:3d}  train {train:.3f}  test {test:.3f}")
