"""Exercise 1: three tracks, three detections, an IoU matrix; greedy against Hungarian."""
import numpy as np
from lab.detection import hungarian

m = np.array([[0.60, 0.55, 0.00],
              [0.50, 0.00, 0.10],
              [0.00, 0.20, 0.40]])
rows, cols = hungarian(1 - m)
print(f"Hungarian: track -> detection {cols.tolist()}, total IoU {m[rows, cols].sum():.2f}")
taken, pairs = set(), []
for k in np.argsort(-m, axis=None):                     # the largest IoU first, greedily
    i, j = divmod(int(k), 3)
    if m[i, j] > 0 and i not in {p[0] for p in pairs} and j not in taken:
        pairs.append((i, j))
        taken.add(j)
print(f"greedy: pairs {sorted(pairs)}, total IoU {sum(m[i, j] for i, j in pairs):.2f}")
