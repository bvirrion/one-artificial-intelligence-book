import sys

import numpy as np
from lab.scaling import GRIDS, run_point

sys.stdout.reconfigure(line_buffering=True)
SIZES = ("G1", "G3", "G4")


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


rows = grid("core")
lengths = sorted({r["tokens_seen"] for r in rows})
loss, params = by(rows, "name", "tokens_seen"), {r["name"]: r["parameters"] for r in rows}
fits = {size: line(lengths, [loss[size, n] for n in lengths]) for size in SIZES}
longest = {r["name"]: r for r in rows if r["tokens_seen"] == lengths[-1]}
print(f"{'size':5s}{'tokens':>11s}{'own cosine':>12s}{'read off the longest run':>26s}")
for size in SIZES:
    curve = {int(n): v for n, v in longest[size]["curve"].items()} | {lengths[-1]: longest[size]["held_out"]}
    for n in sorted(curve):
        own = f"{loss[size, n]:12.4f}" if (size, n) in loss else f"{'':12s}"
        print(f"{size:5s}{n:>11,}{own}{curve[n]:26.4f}")
    s, _, r2 = line(sorted(curve), [curve[n] for n in sorted(curve)])
    print(f"{size}: exponent {-fits[size][0]:.4f} from three runs, {-s:.4f} from one run's curve (R^2 {r2:.4f})")
