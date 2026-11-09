from math import comb

import numpy as np


def interval_labelings(m):
    """Distinct labelings of m points on a line cut out by intervals, counted by trying every interval."""
    x = np.arange(m) + 0.5
    cuts = np.arange(m + 1)  # endpoints between the points are all that matter
    return len({tuple((x > a) & (x < b)) for a in cuts for b in cuts})


def rectangle_labelings(P):
    """Distinct subsets of the points that an axis-aligned rectangle cuts out, by trying every box whose
    sides pass through points (any other box cuts out a subset some such box also cuts out)."""
    xs, ys = np.sort(P[:, 0]), np.sort(P[:, 1])
    found = {tuple(np.zeros(len(P), bool))}
    for i, x0 in enumerate(xs):
        for x1 in xs[i:]:
            for j, y0 in enumerate(ys):
                for y1 in ys[j:]:
                    found.add(tuple((P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)))
    return len(found)


def sauer(m, d):
    return sum(comb(m, i) for i in range(d + 1))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("  m     2^m   intervals  Sauer d=2   rectangles  Sauer d=4")
    for m in (2, 3, 4, 5, 6, 8, 10, 12):
        print(f"{m:3d} {2**m:7d}   {interval_labelings(m):8d}   {sauer(m, 2):8d}   "
              f"{rectangle_labelings(rng.random((m, 2))):9d}   {sauer(m, 4):8d}")
