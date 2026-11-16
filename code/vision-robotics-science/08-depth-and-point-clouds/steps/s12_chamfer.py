"""Comparing clouds: the Chamfer distance, and two ways to keep 32 of 128 points: at
random, and by farthest point sampling. Coverage is the largest distance from a point of
the cloud to the nearest kept point."""
import numpy as np
from scipy.spatial import cKDTree
from shapes import SHAPES, clouds


def chamfer(a, b):
    """Mean squared distance from each point of a to b's nearest, plus from b to a."""
    return (cKDTree(b).query(a)[0] ** 2).mean() + (cKDTree(a).query(b)[0] ** 2).mean()


def farthest(points, k, start=0):
    """Start anywhere; repeatedly add the point farthest from all those kept so far."""
    kept, d = [start], np.linalg.norm(points - points[start], axis=1)
    for _ in range(k - 1):
        kept.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(points - points[kept[-1]], axis=1))
    return np.array(kept)


x, y = clouds(500, seed=2)
first = {c: x[y == c][0] for c in range(len(SHAPES))}
print("Chamfer distance from the first sphere to the first of each shape:")
print("  " + ", ".join(f"{SHAPES[c]} {chamfer(first[0], first[c]):.3f}"
                       for c in range(len(SHAPES))))
print(f"from the first sphere to the second: {chamfer(first[0], x[y == 0][1]):.3f}")
rng = np.random.default_rng(0)
cover = {"random": [], "farthest point": []}
for c in x:
    picks = {"random": rng.choice(128, 32, replace=False), "farthest point": farthest(c, 32)}
    for name, idx in picks.items():
        cover[name].append(cKDTree(c[idx]).query(c)[0].max())
for name, v in cover.items():
    print(f"{name} sampling, 32 of 128 points:"
          f" coverage {np.median(v):.3f} (median of 500 clouds)")
