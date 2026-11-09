import numpy as np
from s01_knn import knn_predict, moons


def ratio(d, n=2000, seed=0):
    """The farthest row's distance over the nearest row's, seen from a random query."""
    rng = np.random.default_rng(seed)
    gaps = np.linalg.norm(rng.random((n, d)) - rng.random(d), axis=1)
    return gaps.max() / gaps.min()


if __name__ == "__main__":
    print("dimension  far / near")
    for d in (2, 10, 100, 1000):
        print(f"{d:9d} {ratio(d):11.2f}")
    X, y, Xt, yt = moons()
    rng = np.random.default_rng(1)
    print("noise columns  k-NN test")
    for extra in (0, 2, 10, 50, 200):
        A = np.c_[X, rng.normal(0, 1, (len(X), extra))]
        B = np.c_[Xt, rng.normal(0, 1, (len(Xt), extra))]
        print(f"{extra:13d} {np.mean(knn_predict(A, y, B, 15) == yt):10.3f}")
