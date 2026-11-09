"""Exercise 5: the floor form weighted by each run's seed noise, where three seeds measure it, and by the median
of those elsewhere."""
import math

import numpy as np
from lab.scaling import GRIDS, STARTS, Law, fit_best, pool, run_point
from scipy.optimize import least_squares

rows = pool()
by = {}
for r in rows + [run_point(p) for g in ("extra", "budget_seeds", "seeds") for p in GRIDS[g]]:
    by.setdefault((r["name"], r["tokens_seen"]), []).append(r["held_out"])
sd = {k: np.std(v, ddof=1) for k, v in by.items() if len(v) == 3}
floor = float(np.median(list(sd.values())))
w = np.array([1 / sd.get((r["name"], r["tokens_seen"]), floor) for r in rows])
P, D, L = (np.array([r[k] for r in rows], float) for k in ("parameters", "tokens_seen", "held_out"))


def law(x):
    return Law("hoffmann", dict(E=x[0], A=math.exp(x[1]), a=x[2], B=math.exp(x[3]), b=x[4]), 0.0, len(rows))


low, high = (0, -20, 0, -20, 0), (L.min(), 40, 2, 40, 2)
fit = min((least_squares(lambda x: w * (law(x).predict(P, D) - L), np.clip(s, low, high), bounds=(low, high))
           for s in STARTS), key=lambda f: f.cost)
weighted, plain = law(fit.x), fit_best(rows)
print(f"median seed sd {floor:.4f}; weights from {w.min():.0f} to {w.max():.0f}")
for label, x in (("unweighted", plain), ("weighted", weighted)):
    resid = x.predict(P, D) - L
    print(f"{label:11s} E {x.params['E']:.3f}, a {x.params['a']:.3f}, b {x.params['b']:.3f}; "
          f"rms of residual/sd {np.sqrt(np.mean((w * resid) ** 2)):.1f}; target {x.predict(934_656, 2**22):.3f}")
