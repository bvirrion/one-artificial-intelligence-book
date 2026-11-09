import sys
import warnings

import numpy as np
from lab.scaling import GRIDS, run_point
from scipy.optimize import least_squares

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
P, D, L = (np.array([r[k] for r in rows], float) for k in ("parameters", "tokens_seen", "held_out"))


def residuals(x):
    """Hoffmann et al.'s form in its raw parameters, E, A, a, B, b, on the log of the loss, as they fitted it."""
    E, A, a, B, b = x
    return np.log(E + A * P**-a + B * D**-b) - np.log(L)


for label, start in (("Hoffmann et al.'s values", (1.69, 406.4, 0.34, 410.7, 0.28)),
                     ("a neutral start", (2.0, 10.0, 0.1, 10.0, 0.1))):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = least_squares(residuals, start)
    E, A, a, B, b = fit.x
    fitted = E + A * P**-a + B * D**-b
    print(f"from {label}: {fit.message}")
    print(f"  E {E:.4g}, A {A:.4g}, a {a:.4g}, B {B:.4g}, b {b:.4g}; rmse {np.sqrt(np.mean((fitted - L) ** 2)):.4f}")
    print(f"  {len(caught)} warnings: {sorted({str(w.message) for w in caught})}")
