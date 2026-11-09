"""The row player's policy in the rock-paper-scissors simplex: the last iterate of simultaneous gradient play, and the
running average, over the first 30,000 steps."""
import numpy as np
from common import load, write_rows

ns = load("s03_average")
ps, qs = ns["play"](ns["RPS"], 30_001)
avg = ns["running_mean"](ps)


def corner(p):
    """Rock at (0, 0), paper at (1, 0), scissors at the top."""
    return p[:, 1] + 0.5 * p[:, 2], np.sqrt(3) / 2 * p[:, 2]


keep = np.r_[np.arange(0, 1000, 5), np.arange(1000, 30_001, 25)]
for name, track in (("last", ps), ("average", avg)):
    x, y = corner(track[keep])
    write_rows(f"simplex_{name}.csv", ["step", "x", "y"], [[int(t), a, b] for t, a, b in zip(keep, x, y, strict=True)])
print(f"last policy at 30,000 {np.round(ps[30_000], 3)}; average {np.round(avg[30_000], 3)}")
