"""Region crossed with account age: four groups, each with a bootstrap interval."""
import numpy as np
from fairkit import X, best, fit, region, test, y

p = fit()
block = p >= best(p)
new = X.account_age_days.to_numpy() < 30
rng = np.random.default_rng(0)
print("group                   orders  frauds   FPR [95 %]               TPR [95 %]")
for r in ("A", "B"):
    for name, m in (("new", new), ("old", ~new)):
        rows = np.flatnonzero(test & (region == r) & m)
        draws = []
        for _ in range(200):
            pick = rng.choice(rows, len(rows))
            b, f = block[pick], y[pick]
            draws.append([b[~f].mean(), b[f].mean()])
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        b, f = block[rows], y[rows]
        print(f"  {r}, {name} accounts {len(rows):10,d} {f.sum():7d}   "
              f"{b[~f].mean():5.2%} [{lo[0]:.2%}, {hi[0]:.2%}]   "
              f"{b[f].mean():5.1%} [{lo[1]:.1%}, {hi[1]:.1%}]")
