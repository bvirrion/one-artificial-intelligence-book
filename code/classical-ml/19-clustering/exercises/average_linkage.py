"""Exercise 6: average linkage, by the size-weighted update, against scikit-learn."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_lloyd import blobs  # noqa: E402
from s10_agglomerative import cut  # noqa: E402
from s11_bridge import bridged  # noqa: E402
from sklearn.cluster import AgglomerativeClustering  # noqa: E402
from sklearn.datasets import make_moons  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402


def average(X):
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    ids, sizes, merges = list(range(len(X))), np.ones(len(X)), []
    for new in range(len(X), 2 * len(X) - 1):
        i, j = np.unravel_index(d.argmin(), d.shape)
        merges.append((ids[i], ids[j], float(d[i, j]), int(sizes[i] + sizes[j])))
        d[i] = (sizes[i] * d[i] + sizes[j] * d[j]) / (sizes[i] + sizes[j])  # mean over all pairs of points
        d[:, i] = d[i]
        d[i, i] = np.inf
        sizes[i] += sizes[j]
        d = np.delete(np.delete(d, j, 0), j, 1)
        sizes = np.delete(sizes, j)
        ids[i] = new
        del ids[j]
    return merges


def main():
    out = {}
    for name, (X, truth, k) in {"blobs": (*blobs(), 3), "moons": (*make_moons(200, noise=0.05, random_state=0), 2),
                                "bridge": (*bridged(), 2)}.items():
        mine = cut(average(X), len(X), k)
        theirs = AgglomerativeClustering(k, linkage="average").fit_predict(X)
        out[name] = (round(adjusted_rand_score(truth, mine), 2), round(adjusted_rand_score(mine, theirs), 2))
    return out


if __name__ == "__main__":
    print(main())
