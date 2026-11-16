"""The assignment of least total cost: scipy's solver against all 120 orders of a 5 x 5 cost
matrix, then the matching of 8 query boxes to 3 objects."""
import itertools

import numpy as np
from lab.detection import hungarian, iou

rng = np.random.default_rng(0)
cost = rng.uniform(0, 1, (5, 5)).round(2)
rows, cols = hungarian(cost)
totals = {p: cost[range(5), list(p)].sum() for p in itertools.permutations(range(5))}
best = min(totals, key=totals.get)
print(cost)
print(f"Hungarian: columns {cols.tolist()}, total {cost[rows, cols].sum():.2f}")
print(f"all 120 orders: best {list(best)}, total {totals[best]:.2f}")
greedy, used = 0.0, set()
for r in range(5):
    c = min((c for c in range(5) if c not in used), key=lambda c: cost[r, c])
    used.add(c)
    greedy += cost[r, c]
print(f"greedy, each row taking its cheapest free column: total {greedy:.2f}")

objects = np.array([[10, 10, 26, 26], [30, 8, 44, 22], [12, 40, 30, 58]], float)
near = objects + rng.normal(0, 2, (3, 4))                # three queries near the objects,
far = rng.uniform(0, 48, (5, 2))[:, [0, 1, 0, 1]] + [0, 0, 12, 12]   # five anywhere
queries = np.concatenate([near, far])[rng.permutation(8)]
q, o = hungarian(1 - iou(queries, objects))              # cost: 1 - IoU, 8 rows and 3 columns
print("queries matched to objects 0, 1, 2:", q[np.argsort(o)].tolist(),
      "IoUs", np.round(iou(queries, objects)[q, o][np.argsort(o)], 3).tolist())
