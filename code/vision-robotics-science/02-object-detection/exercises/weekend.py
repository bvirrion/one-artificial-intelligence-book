"""Weekend problem: a warehouse counter on shelves of boxes seen side by side."""
import itertools

import numpy as np
from lab.detection import average_precision, iou, nms

s = 16.0
# Part I: two boxes of side 16, centres 6 pixels apart
a, b = [0, 0, s, s], [6, 0, 6 + s, s]
print(f"I. intersection {(s - 6) * s:.0f}, union {2 * s * s - (s - 6) * s:.0f},"
      f" IoU {iou(a, b)[0, 0]:.4f}; (s - d) / (s + d) = {(s - 6) / (s + 6):.4f}")

c = [6, 6, 6 + s, 6 + s]
print(f"   diagonal: intersection {(s - 6) ** 2:.0f}, union {2 * s * s - (s - 6) ** 2:.0f},"
      f" IoU {iou(a, c)[0, 0]:.4f}")

# Part II: NMS on a printed list
xs = np.array([0, 1, 6, 12, 30])
scores = np.array([0.90, 0.95, 0.60, 0.80, 0.70])
boxes = np.stack([xs, 0 * xs, xs + s, 0 * xs + s], 1).astype(float)
print("II. pairwise IoU\n", iou(boxes, boxes).round(3))
for t in (0.3, 0.5, 0.7):
    print(f"    NMS at {t}: keeps boxes at x = {xs[nms(boxes, scores, t)].tolist()}")

# Part III: AP of a printed ranking on one shelf of four boxes
gt = np.stack([[0, 0, s, s], [20, 0, 20 + s, s], [40, 0, 40 + s, s], [60, 0, 60 + s, s]]).astype(float)
pred = np.array([[1, 0, 17, 16], [21, 1, 37, 17], [10, 0, 26, 16], [41, 0, 57, 16], [0, 1, 16, 17]], float)
sc = np.array([0.9, 0.85, 0.7, 0.6, 0.5])
ap, rec, prec = average_precision([(pred, sc)], [gt])
print("III. IoU with the truth\n", iou(pred, gt).round(3))
print("    recall", rec.round(3).tolist(), "precision", prec.round(3).tolist(), f"AP {ap:.4f}")
keep = nms(pred, sc, 0.5)
ap2, rec2, prec2 = average_precision([(pred[keep], sc[keep])], [gt])
print(f"    NMS at 0.5 keeps {keep.tolist()}; AP after it {ap2:.4f}")

# Part IV: counting shelves; when do two true boxes suppress each other?
order_counts = []
for perm in itertools.permutations(range(6)):     # each box suppresses only its neighbours
    kept = set()
    for i in perm:
        if i - 1 not in kept and i + 1 not in kept:
            kept.add(i)
    order_counts.append(len(kept))
print(f"IV. a row of 6, neighbours only, random order: {np.mean(order_counts):.3f} kept on average")
rng = np.random.default_rng(0)
print("    side 16; centres d apart; perfect detector with 0.5-pixel jitter; 200 shelves of 6 boxes")
for t in (0.3, 0.5, 0.7):
    limit = s * (1 - t) / (1 + t)
    row = []
    for d in np.arange(2, 15, 1.0):
        counted = []
        for _ in range(200):
            x = np.arange(6) * d
            truth = np.stack([x, 0 * x, x + s, 0 * x + s], 1)
            found = truth + rng.normal(0, 0.5, truth.shape)
            counted.append(len(nms(found, rng.uniform(0, 1, 6), t)))
        row.append((d, np.mean(counted)))
    first = min(d for d, c in row if c > 5.99)
    print(f"    NMS at {t}: crowding limit s (1 - t) / (1 + t) = {limit:.2f};"
          f" every box counted from d = {first:.0f}")
    print("      mean count at d = 2..14:", " ".join(f"{c:.2f}" for _, c in row))
