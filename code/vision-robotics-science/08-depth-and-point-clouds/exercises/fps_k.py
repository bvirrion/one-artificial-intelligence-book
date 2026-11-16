"""Exercise 6: coverage (largest distance from a point to the nearest kept one) of random
and farthest point sampling, keeping 8, 16, 32 and 64 of 128 points; median of 200 clouds."""
import _load  # noqa: F401
import numpy as np
from scipy.spatial import cKDTree
from shapes import clouds


def farthest(points, k, start=0):
    kept, d = [start], np.linalg.norm(points - points[start], axis=1)
    for _ in range(k - 1):
        kept.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(points - points[kept[-1]], axis=1))
    return np.array(kept)


x, _ = clouds(200, seed=2)
rng = np.random.default_rng(0)
for k in (8, 16, 32, 64):
    rand = [cKDTree(c[rng.choice(128, k, replace=False)]).query(c)[0].max() for c in x]
    far = [cKDTree(c[farthest(c, k)]).query(c)[0].max() for c in x]
    print(f"keep {k:2d}: random {np.median(rand):.3f}, farthest point {np.median(far):.3f},"
          f" ratio {np.median(rand) / np.median(far):.2f}")
