"""Intersection over union: by hand for one pair, then for every pair of two sets at once."""
import numpy as np
from lab.detection import iou


def iou_by_hand(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])                # the overlap's width and height,
    h = min(a[3], b[3]) - max(a[1], b[1])                # negative when the boxes miss
    inter = max(w, 0) * max(h, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


sq = [0, 0, 10, 10]
pairs = {"touching": (sq, [10, 0, 20, 10]), "nested": (sq, [2, 2, 7, 7]),
         "disjoint": (sq, [20, 20, 30, 30]), "half shifted": (sq, [5, 0, 15, 10])}
for name, (a, b) in pairs.items():
    print(f"{name:>12}: by hand {iou_by_hand(a, b):.4f}, vectorised {iou(a, b)[0, 0]:.4f}")

rng = np.random.default_rng(0)
corner = rng.uniform(0, 48, (2, 400, 2))
a, b = (np.concatenate([c, c + rng.uniform(2, 16, (400, 2))], 1) for c in corner)
slow = np.array([[iou_by_hand(p, q) for q in b] for p in a])
fast = iou(a, b)                                          # (400, 400) in one call
print(f"400 x 400 pairs: largest difference {np.abs(slow - fast).max():.1e};"
      f" {(fast > 0).mean():.1%} of the pairs overlap")
