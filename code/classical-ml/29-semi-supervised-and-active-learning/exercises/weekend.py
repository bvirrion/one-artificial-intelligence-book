"""Weekend problem: the labelling budget. Margin sampling against random labels on the digits, 20 draws:
labels needed for each target accuracy, their ratio, and the budget below which random did as well."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_curve import digits  # noqa: E402
from s08_active import random_order, run  # noqa: E402
from s09_strategies import margin  # noqa: E402

TARGETS = (0.85, 0.90, 0.93)


def curves(seeds=20, budget=400):
    (Xp, yp), (Xt, yt) = digits()
    out = {}
    for name, score in (("random", random_order), ("margin", margin)):
        out[name] = [dict(run(Xp, yp, Xt, yt, score, s, budget=budget, stop=max(TARGETS))[0]) for s in range(seeds)]
    return out


def need(curve, target):
    return min(n for n, a in curve.items() if a >= target)


def solve(seeds=20):
    c = curves(seeds)
    result = {}
    for t in TARGETS:
        r = np.array([need(x, t) for x in c["random"]])
        m = np.array([need(x, t) for x in c["margin"]])
        ratio = r / m
        result[t] = {"random": float(np.median(r)), "margin": float(np.median(m)),
                     "ratio_median": round(float(np.median(ratio)), 2),
                     "ratio_q1": round(float(np.quantile(ratio, 0.25)), 2),
                     "ratio_q3": round(float(np.quantile(ratio, 0.75)), 2),
                     "ratio_min": round(float(ratio.min()), 2), "ratio_max": round(float(ratio.max()), 2),
                     "margin_slower": int(np.sum(ratio < 1))}
    # paired difference at small budgets: same seed, same 10 starting labels
    sizes = list(range(10, 65, 5))
    diff = np.array([[x[n] - y[n] for n in sizes] for x, y in zip(c["margin"], c["random"], strict=True)])
    mean, se = diff.mean(0), diff.std(0, ddof=1) / np.sqrt(len(diff))
    ahead = [n for n, mu, s in zip(sizes, mean, se, strict=True) if mu > 2 * s]
    result["paired"] = {n: (round(float(mu), 3), round(float(s), 3)) for n, mu, s in zip(sizes, mean, se, strict=True)}
    result["first_clear_lead"] = min(ahead) if ahead else None
    return result


if __name__ == "__main__":
    for k, v in solve().items():
        print(k, v)
