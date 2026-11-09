import sys

import numpy as np
from lab.scaling import GRIDS, run_point

sys.stdout.reconfigure(line_buffering=True)
SIZES = ("G1", "G3", "G4")
ALL = ("G1", "G2", "G3", "G4", "G5")


def grid(*names):
    """The results of the named grids, each run trained once and read from the cache after that."""
    return [run_point(p) for name in names for p in GRIDS[name]]


def by(rows, *keys):
    """The held-out loss of each run, keyed by (size, tokens seen) or any other fields."""
    return {tuple(r["name"] if k == "name" else r[k] for k in keys): r["held_out"] for r in rows}




def line(x, y):
    """A straight line in log-log axes, log y = c + s log x, by least squares: s, c and R^2 in log space."""
    X, Y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    s, c = np.polyfit(X, Y, 1)
    return s, c, 1 - np.sum((Y - c - s * X) ** 2) / np.sum((Y - Y.mean()) ** 2)


rows = [r for r in grid("core", "extra") if r["point"]["seed"] == 1 and r["point"]["batch"] == 16]
lengths = sorted({r["tokens_seen"] for r in rows})
loss, params = by(rows, "name", "tokens_seen"), {r["name"]: r["parameters"] for r in rows}
print(f"{'tokens':>10s}" + "".join(f"{s:>8s}" for s in ALL) + "   exponent in P   R^2")
for n in lengths:
    sizes = [s for s in ALL if (s, n) in loss]
    s, c, r2 = line([params[k] for k in sizes], [loss[k, n] for k in sizes])
    print(f"{n:>10,}" + "".join(f"{loss[k, n]:8.3f}" if (k, n) in loss else f"{'':8s}" for k in ALL)
          + f"   {-s:+13.4f}   {r2:.3f}")
