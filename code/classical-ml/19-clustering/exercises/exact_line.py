"""Exercise 7: on a line, k-means can be solved exactly by dynamic programming. How far is Lloyd?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_lloyd import lloyd  # noqa: E402
from s04_kmeanspp import kmeans_pp  # noqa: E402


def exact(x, k):
    """Groups of an optimal solution are runs of the sorted values; best[j][i] covers the first i values."""
    x = np.sort(x)
    s, s2 = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(x ** 2)]

    def cost(a, b):  # sum of squares of x[a:b] about its mean
        return s2[b] - s2[a] - (s[b] - s[a]) ** 2 / (b - a)
    n = len(x)
    best = np.full((k + 1, n + 1), np.inf)
    best[0, 0] = 0.0
    for j in range(1, k + 1):
        for i in range(j, n + 1):
            best[j, i] = min(best[j - 1, a] + cost(a, i) for a in range(j - 1, i))
    return float(best[k, n])


def main(seed=0):
    rng = np.random.default_rng(seed)
    x = np.r_[rng.normal(0, 1, 40), rng.normal(5, 1, 40), rng.normal(7, 0.5, 20), rng.normal(15, 2, 50)]  # generated
    opt = exact(x, 4)
    X = x[:, None]
    finals = np.array([lloyd(X, kmeans_pp(X, 4, np.random.default_rng(s)))[2][-1] for s in range(100)])
    return round(opt, 3), round(float(finals.min() / opt), 4), round(float(finals.mean() / opt), 4), \
        round(float(np.mean(finals < opt + 1e-6)), 2)


if __name__ == "__main__":
    print(main())
