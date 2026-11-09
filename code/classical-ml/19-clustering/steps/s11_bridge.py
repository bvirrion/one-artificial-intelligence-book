import numpy as np
from s06_gallery import kmeans
from s10_agglomerative import agglomerate, cut
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score


def bridged(seed=0):
    """Generated: two round groups joined by a thin line of 12 points."""
    rng = np.random.default_rng(seed)
    left, right = rng.normal([0, 0], 0.7, (100, 2)), rng.normal([6, 0], 0.7, (100, 2))
    line = np.c_[np.linspace(1.5, 4.5, 12), rng.normal(0, 0.05, 12)]
    labels = np.r_[np.zeros(100, int), np.ones(100, int), (np.linspace(1.5, 4.5, 12) > 3).astype(int)]
    return np.r_[left, right, line], labels


if __name__ == "__main__":
    tables = {"two moons": make_moons(200, noise=0.05, random_state=0), "bridge": bridged()}
    print("table       single   complete   k-means   (ARI against the planted groups)")
    for name, (X, truth) in tables.items():
        scores = [adjusted_rand_score(truth, cut(agglomerate(X, link), len(X), 2)) for link in ("single", "complete")]
        scores.append(adjusted_rand_score(truth, kmeans(X, 2)[1]))
        print(f"{name:10s} " + "  ".join(f"{s:8.2f}" for s in scores))
    X, truth = tables["bridge"]
    sizes = np.bincount(cut(agglomerate(X, "single"), len(X), 2)).tolist()
    print(f"single linkage on the bridge: cluster sizes {sizes}")
