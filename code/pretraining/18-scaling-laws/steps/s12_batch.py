import sys

import numpy as np
from lab.scaling import GRIDS, fit_law, run_point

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


rows = grid("core", "extra", "batch")
book = [r for r in rows if r["point"]["seed"] == 1 and r["point"]["batch"] == 16]
quick = {r["name"]: r for r in rows if r["point"]["batch"] == 64}
mixed = [quick[r["name"]] if r["tokens_seen"] == 2**22 else r for r in book]
for size, r in quick.items():
    print(f"{size} on {r['tokens_seen']:,} tokens: {r['updates']} updates of 64 windows {r['held_out']:.4f}, "
          f"{4 * r['updates']} of 16 {by(book, 'name', 'tokens_seen')[size, r['tokens_seen']]:.4f}")
for label, used in (("B = 16 throughout", book), ("B = 64 on 4M tokens", mixed)):
    loss = by(used, "name", "tokens_seen")
    lengths = sorted({n for _, n in loss})
    fits = {size: line(lengths, [loss[size, n] for n in lengths]) for size in SIZES}
    law = fit_law([r for r in used if r["tokens_seen"] > 2**18], "hoffmann")
    print(f"{label:20s}" + "".join(f"{size} {-s:.4f} (R^2 {r2:.3f})  " for size, (s, _, r2) in fits.items())
          + f"law: rmse {law.rmse:.4f}, E {law.params['E']:.3f}, b {law.params['b']:.3f}")
