"""Exercise 5: two automatic rules for k, on blobs and on noise."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_lloyd import blobs  # noqa: E402
from s06_gallery import kmeans  # noqa: E402
from s08_silhouette import silhouette  # noqa: E402


def rules(X):
    inertia = {k: kmeans(X, k)[2][-1] for k in range(1, 9)}
    ratio = {k: (inertia[k - 1] - inertia[k]) / (inertia[k] - inertia[k + 1]) for k in range(2, 8)}
    sil = {k: silhouette(X, kmeans(X, k)[1]) for k in range(2, 9)}
    return max(ratio, key=ratio.get), round(max(ratio.values()), 2), max(sil, key=sil.get)


def main():
    noise = np.random.default_rng(0).uniform(0, 7, (300, 2))
    return rules(blobs()[0]), rules(noise)


if __name__ == "__main__":
    print(main())
