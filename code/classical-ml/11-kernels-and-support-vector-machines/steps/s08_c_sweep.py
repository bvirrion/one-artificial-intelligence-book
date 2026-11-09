import numpy as np
from s04_hinge import clouds
from s05_smo_core import smo, weights


def split(gap=1.2, seed=1):
    X, y = clouds(600, gap=gap, seed=seed)
    return X[:300], y[:300], X[300:], y[300:]


if __name__ == "__main__":
    X, y, Xt, yt = split()
    K = X @ X.T
    print("C        margin  support  train   test")
    for C in (0.001, 0.01, 0.1, 1.0, 10.0):
        alpha, b, _ = smo(K, y, C)
        w = weights(alpha, y, X)
        train, test = np.mean(np.sign(X @ w + b) == y), np.mean(np.sign(Xt @ w + b) == yt)
        print(f"{C:<8} {2 / np.linalg.norm(w):6.2f} {int((alpha > 1e-6).sum()):8d} {train:6.3f} {test:6.3f}")
