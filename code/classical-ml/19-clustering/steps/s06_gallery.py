import numpy as np
from s01_lloyd import blobs, lloyd
from s04_kmeanspp import kmeans_pp
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score


def gallery(seed=0):
    """Generated: four tables where the groups are not round and equal."""
    rng = np.random.default_rng(seed)
    moons, m = make_moons(400, noise=0.06, random_state=seed)
    X, b = blobs(300, seed)
    stretched = X @ np.array([[0.6, -0.64], [-0.4, 0.85]])  # a linear stretch: elongated groups
    big = np.r_[rng.normal(0, 1.5, (500, 2)), rng.normal([4.0, 0.0], 0.3, (25, 2))]  # a crowd and a small group
    units = np.c_[X[:, 0] * 1000, X[:, 1]]  # the first column in metres, the second in kilometres
    return {"moons": (moons, m, 2), "stretched": (stretched, b, 3),
            "unequal sizes": (big, np.repeat([0, 1], [500, 25]), 2), "mixed units": (units, b, 3)}


def kmeans(X, k, seeds=10):
    """Best of ten k-means++ starts, by inertia."""
    runs = [lloyd(X, kmeans_pp(X, k, np.random.default_rng(s))) for s in range(seeds)]
    return min(runs, key=lambda r: r[2][-1])


if __name__ == "__main__":
    for name, (X, truth, k) in gallery().items():
        centres, labels, history = kmeans(X, k)
        print(f"{name:14s} k = {k}: inertia {history[-1]:12.1f}, agreement with the planted groups (ARI)"
              f" {adjusted_rand_score(truth, labels):.2f}")
