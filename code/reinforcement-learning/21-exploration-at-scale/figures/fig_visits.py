"""Visits to each of the 11 x 11 cells of the maze over a whole run of 60,000 steps, seed 0, for PPO alone and the
three bonuses, without the TV; log10(1 + visits), from the cached runs of s05 to s07, each loaded from its own step
so that the cache keys match."""
import numpy as np
from common import load, write_rows

STEPS = {"none": load("s05_maze"), "count": load("s06_hash"), "rnd": load("s07_rnd")}
STEPS["curiosity"] = STEPS["rnd"]
for method in ("none", "count", "rnd", "curiosity"):
    visits = np.array(STEPS[method]["trained"](0, method)["visits"])
    rows = [[i, j, float(np.log10(1 + visits[i, j]))] for j in range(11) for i in range(11)]
    write_rows(f"visits_{method}.csv", ["x", "y", "v"], rows)
    right = visits[5:].sum() / visits.sum()
    print(f"{method:9s}: {(visits > 0).sum():3d} cells, share of steps in the right room {right:.1%}, "
          f"most visited cell {visits.max():,}, goal cell {visits[10, 0]:,}")
