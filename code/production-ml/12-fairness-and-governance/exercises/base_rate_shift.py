"""Region B with twice its fraud rate: keep every fraud and half its good orders."""
import numpy as np
from fairkit import best, fit, rates, region, test, y

p = fit()
t = best(p)
block = p >= t
b = test & (region == "B")
keep = b & (y | (np.random.default_rng(0).random(len(y)) < 0.5))
print("region B, days 270-364   fraud rate   FPR     TPR   precision  mean score - rate")
for name, rows in (("as generated", b), ("half the good orders", keep)):
    _, fpr, tpr, ppv = rates(block, rows)
    print(f"  {name:21s} {y[rows].mean():9.2%} {fpr:7.2%} {tpr:6.1%} {ppv:9.1%} "
          f"{p[rows].mean() - y[rows].mean():+12.4f}")
