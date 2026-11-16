"""Equalised odds with one threshold a region and no coin: the cheapest close pair."""
import numpy as np
from fairkit import FINE, amount, best, fit, per_region, region, table, val, y

p = fit()
t = best(p)
curve = {}
for r in ("A", "B"):  # FPR, TPR and money lost on validation, at every threshold
    m = val & (region == r)
    flag = p[m][None, :] >= FINE[:, None]
    good, fraud, loss = ~y[m], y[m], amount[m] + 15
    curve[r] = (flag[:, good].mean(1), flag[:, fraud].mean(1),
                25 * flag[:, good].sum(1) + (~flag[:, fraud] * loss[fraud]).sum(1))
(fa, ta, la), (fb, tb, lb) = curve["A"], curve["B"]
i = list(FINE).index(round(t, 3))
print(f"one threshold {t}, validation gaps: FPR {abs(fa[i] - fb[i]):.3%}, "
      f"TPR {abs(ta[i] - tb[i]):.1%}")
for tol in (0.01, 0.02, 0.05):
    ok = (np.abs(fa[:, None] - fb[None, :]) <= 0.0005) & (np.abs(ta[:, None] - tb[None, :]) <= tol)
    lost = np.where(ok, la[:, None] + lb[None, :], np.inf)
    a, b = np.unravel_index(lost.argmin(), lost.shape)
    print(f"FPR within 0.05 points, TPR within {tol:.0%}: {ok.sum()} pairs", end="")
    if ok.any():
        print(f", cheapest A {FINE[a]}, B {FINE[b]}, "
              f"validation cost {1000 * lost[a, b] / val.sum():.0f}")
        table(f"  on test, A {FINE[a]}, B {FINE[b]}", per_region(p, {"A": FINE[a], "B": FINE[b]}))
    else:
        print()
