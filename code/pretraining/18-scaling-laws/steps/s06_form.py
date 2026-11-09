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


rows = [r for r in grid("core", "extra") if r["point"]["seed"] == 1 and r["point"]["batch"] == 16]
lengths = sorted({r["tokens_seen"] for r in rows})
loss, params = by(rows, "name", "tokens_seen"), {r["name"]: r["parameters"] for r in rows}
UNITS = {"E": "nats", "A": "nats x params^a", "a": "", "B": "nats x tokens^b", "b": "",
         "c": "log nats", "Pc": "params", "Dc": "tokens", "aP": "", "aD": ""}
for label, used in (("all 13 runs", rows), ("past 262,144 tokens", [r for r in rows if r["tokens_seen"] > 2**18])):
    print(f"{label}:")
    for form in ("line", "kaplan", "hoffmann"):
        law = fit_law(used, form)
        shown = ", ".join(f"{k} {v:.4g}" + (f" ({UNITS[k]})" if UNITS[k] else "") for k, v in law.params.items())
        print(f"  {form:9s} rmse {law.rmse:.4f}: {shown}")
        print(f"  {'':9s} 100 times G5 on 10^12 tokens: {law.predict(100 * params['G5'], 1e12):.3f}")
