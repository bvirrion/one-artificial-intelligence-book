import math

import numpy as np
from lab.scaling import GRIDS, STARTS, Law, fit_best, pool, run_point
from scipy.optimize import least_squares

rows = pool()
TARGET = (934_656, 2**22)
P, D, L = (np.array([r[k] for r in rows], float) for k in ("parameters", "tokens_seen", "held_out"))


def seeds():
    """Every run with other seeds, by (size, tokens): the losses of seeds 1, 2 and 3."""
    by = {}
    for r in rows + [run_point(p) for name in ("extra", "budget_seeds", "seeds") for p in GRIDS[name]]:
        by.setdefault((r["name"], r["tokens_seen"]), {})[r["point"]["seed"]] = r["held_out"]
    return {k: [v[s] for s in (1, 2, 3)] for k, v in by.items() if len(v) == 3}


print(f"{'run':21s}{'seeds 1, 2, 3':>26s}{'sd':>8s}{'sd / L':>8s}")
for (name, tokens), losses in sorted(seeds().items(), key=lambda kv: np.mean(kv[1])):
    print(f"{name:8s}{tokens:13,}  {', '.join(f'{v:.4f}' for v in losses):>24s}{np.std(losses, ddof=1):8.4f}"
          f"{np.std(losses, ddof=1) / np.mean(losses):8.4f}")


def fit_log():
    """The floor form fitted to log L instead of L, from the lab's 108 starting points."""
    def law(x):
        return Law("hoffmann", dict(E=x[0], A=math.exp(x[1]), a=x[2], B=math.exp(x[3]), b=x[4]), 0.0, len(rows))
    high = (L.min(), 40, 2, 40, 2)
    low = (0, -20, 0, -20, 0)
    fits = [least_squares(lambda x: np.log(law(x).predict(P, D) / L), np.clip(s, low, high), bounds=(low, high))
            for s in STARTS]
    return law(min(fits, key=lambda f: f.cost).x)


for label, law in (("on L", fit_best(rows)), ("on log L", fit_log())):
    resid = law.predict(P, D) - L
    print(f"{label:9s} E {law.params['E']:.3f}, a {law.params['a']:.3f}, b {law.params['b']:.3f}; "
          f"rmse {np.sqrt(np.mean(resid**2)):.4f}, worst {np.abs(resid).max():.4f}; target {law.predict(*TARGET):.3f}")
