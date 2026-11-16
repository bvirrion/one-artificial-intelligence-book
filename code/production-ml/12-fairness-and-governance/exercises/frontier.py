"""The weekend problem: what each definition of fair costs, one threshold a region."""
import numpy as np
from fairkit import FINE, amount, best, fit, region, test, y

p = fit()
t = best(p)
i0 = list(FINE).index(round(t, 3))


def curves(rows):
    """FPR, TPR, precision and money lost in each region at every threshold of FINE."""
    out = {}
    for r in ("A", "B"):
        m = rows & (region == r)
        flag = p[m][None, :] >= FINE[:, None]
        good, fraud, loss = ~y[m], y[m], amount[m] + 15
        blocked = flag.sum(1)
        out[r] = dict(fpr=flag[:, good].mean(1), tpr=flag[:, fraud].mean(1),
                      ppv=np.where(blocked > 0, flag[:, fraud].sum(1) / np.maximum(blocked, 1), 0),
                      lost=25 * flag[:, good].sum(1) + (~flag[:, fraud] * loss[fraud]).sum(1))
    return out


def grid(c, key):
    """The gap B - A of one rate for every pair (threshold A, threshold B)."""
    return c["B"][key][None, :] - c["A"][key][:, None]


T = curves(test)  # the test days themselves: the best any pair of thresholds could do
cost = 1000 * (T["A"]["lost"][:, None] + T["B"]["lost"][None, :]) / test.sum()
gap = {k: np.abs(grid(T, k)) for k in ("fpr", "tpr", "ppv")}
TOL = {"fpr": 0.0005, "tpr": 0.02, "ppv": 0.02}  # 0.05 points of FPR, 2 points of the others
NAME = {"fpr": "FPR", "tpr": "TPR", "ppv": "precision"}


def cheapest(keys, rel_fpr=None):
    """The pair of lowest cost whose gaps in `keys` are all within TOL."""
    ok = np.ones_like(cost, bool)
    for k in keys:
        ok &= gap[k] <= TOL[k]
    if rel_fpr is not None:  # FPR within a share of itself, not a fixed number of points
        ok &= gap["fpr"] <= rel_fpr * T["A"]["fpr"][:, None]
    c = np.where(ok, cost, np.inf)
    a, b = np.unravel_index(c.argmin(), c.shape)
    label = " and ".join(NAME[k] for k in keys) + ("" if rel_fpr is None else
                                                    f", FPR within {rel_fpr:.0%}")
    if not ok.any():
        return print(f"  {label:42s} no pair")
    print(f"  {label:42s} {ok.sum():6,d}  {FINE[a]:5.3f}  {FINE[b]:5.3f}  {c[a, b]:5.0f}"
          f"  A: FPR {T['A']['fpr'][a]:.3%}, TPR {T['A']['tpr'][a]:.1%}")


print(f"Part I: {len(FINE)} thresholds a region, {len(FINE) ** 2:,} pairs; one threshold "
      f"{t}: cost {cost[i0, i0]:.0f}; gaps FPR {grid(T, 'fpr')[i0, i0] * 100:+.2f}, TPR "
      f"{grid(T, 'tpr')[i0, i0] * 100:+.1f}, precision {grid(T, 'ppv')[i0, i0] * 100:+.1f} points")
a, b = np.unravel_index(cost.argmin(), cost.shape)
print(f"  cheapest pair, no constraint: A {FINE[a]}, B {FINE[b]}, cost {cost[a, b]:.0f}")
print("equal within 0.05 points of FPR, 2 points of TPR and precision; pairs, A, B, cost")
print("Part II: one rate")
for k in ("fpr", "tpr", "ppv"):
    cheapest([k])
print("Part III: two rates")
for keys in (["fpr", "ppv"], ["fpr", "tpr"], ["tpr", "ppv"]):
    cheapest(keys)
print("Part IV: all three")
cheapest(["fpr", "tpr", "ppv"])
for share in (0.5, 0.2, 0.1):
    cheapest(["tpr", "ppv"], rel_fpr=share)
