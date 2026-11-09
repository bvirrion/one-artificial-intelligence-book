"""The first move's posterior at the start of the deterministic grid, 6 steps, against the temperature alpha."""
import numpy as np
from common import load, write_rows

ns = load("s05_underflow")
P, R, start, goal = ns["grid"]()
rows = []
for alpha in np.unique(np.r_[np.geomspace(0.03, 10, 41), 0.1, 0.3, 1.0, 3.0]):
    pi = ns["soft_vi"](P, R, 6, alpha)[1][0][start]
    rows.append([alpha, *pi])
write_rows("alpha.csv", ["alpha", "up", "right", "down", "left"], rows)
right = {round(r[0], 3): r[2] for r in rows}
print(f"p(right) at alpha 0.1, 0.3, 1, 3: {[round(float(right[a]), 3) for a in (0.1, 0.3, 1.0, 3.0)]}")
lo, hi = max(r[0] for r in rows if r[2] >= 0.5), min(r[0] for r in rows if r[2] < 0.5)
for _ in range(50):  # bisection between the grid points on either side of one half
    mid = (lo * hi) ** 0.5
    lo, hi = (mid, hi) if ns["soft_vi"](P, R, 6, mid)[1][0][start][1] >= 0.5 else (lo, mid)
print(f"p(right) crosses one half at alpha {lo:.3f}")
