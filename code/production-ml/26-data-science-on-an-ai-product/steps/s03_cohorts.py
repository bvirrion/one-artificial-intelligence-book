"""A support assistant as a product, and its customers (chapter 26)."""
import numpy as np
from product import simulate, solve_rates

old = solve_rates()
conv, people = simulate(old, old)  # every customer on the old version
signup = people["signup"]
print("share of each week's sign-ups active k weeks later")
print("cohort  size   " + "  ".join(f"k={k}" for k in range(5)))
curves = []
for c in range(4):  # cohorts followed for 4 weeks before the test starts
    who = np.flatnonzero(signup == c)
    curve = []
    for k in range(5):
        m = conv["week"] == c + k
        curve.append(np.isin(who, conv["user"][m]).mean())
    curves.append(curve)
    print(f"week {c} {who.size:5d}  " + "  ".join(f"{x:.2f}" for x in curve))
later = np.mean(curves[1:], axis=0)
print("weeks 1-3 mean   " + "  ".join(f"{x:.2f}" for x in later))
v = people["visitor"]
print(f"launch week: {v.sum()} of {np.sum(signup == 0)} sign-ups came only to look")
