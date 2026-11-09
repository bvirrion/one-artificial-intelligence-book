"""Weekend problem: the k-means++ ratio on a town of 12 houses, against the exact optimum."""
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_lloyd import assign, lloyd  # noqa: E402
from s04_kmeanspp import kmeans_pp  # noqa: E402


def town(seed=4):
    """Generated: 12 houses in three loose villages, coordinates in kilometres."""
    rng = np.random.default_rng(seed)
    villages = np.array([[0.0, 0.0], [6.0, 1.0], [3.0, 5.0]])
    return np.round(villages[np.arange(12) % 3] + rng.normal(0, 1.5, (12, 2)), 2)


def optimum(X, k=3):
    """Every labelling of the houses into k groups: 3^12 = 531 441 of them, each partition counted k! times."""
    labels = np.array(list(itertools.product(range(k), repeat=len(X))), dtype=np.int8)
    total = np.zeros(len(labels))
    for c in range(k):
        member = (labels == c).astype(float)
        count = member.sum(1)
        s = member @ X
        sq = member @ (X ** 2).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            total += np.where(count > 0, sq - (s ** 2).sum(1) / count, 0.0)  # sum of squares about the mean
    full = (np.stack([(labels == c).any(1) for c in range(k)]).all(0))
    total[~full] = np.inf  # an empty hub does not count as a choice of three
    best = int(total.argmin())
    return float(total[best]), labels[best]


def ratios(X, best, k=3, seeds=1000):
    seeded, final = [], []
    for seed in range(seeds):
        start = kmeans_pp(X, k, np.random.default_rng(seed))
        seeded.append(assign(X, start)[1] / best)
        final.append(lloyd(X, start)[2][-1] / best)
    return np.array(seeded), np.array(final)


if __name__ == "__main__":
    X = town()
    best, labels = optimum(X)
    print(f"optimum: {best:.3f}, group sizes {np.bincount(labels).tolist()}")
    seeded, final = ratios(X, best)
    print(f"bound 8(ln 3 + 2) = {8 * (math.log(3) + 2):.2f}")
    print(f"seeding alone: mean ratio {seeded.mean():.3f}, worst {seeded.max():.3f}")
    print(f"after Lloyd: mean ratio {final.mean():.4f}, worst {final.max():.3f},"
          f" share at the optimum {np.mean(final < 1 + 1e-9):.3f}")
    rnd = np.array([lloyd(X, X[np.random.default_rng(s).choice(12, 3, replace=False)])[2][-1] / best
                    for s in range(1000)])
    print(f"random starts after Lloyd: mean {rnd.mean():.4f}, worst {rnd.max():.3f},"
          f" share {np.mean(rnd < 1 + 1e-9):.3f}")
