import itertools

import numpy as np
from ablate import PARTS, corners, runs

terms = [(p,) for p in PARTS] + list(itertools.combinations(PARTS, 2))
rows, y = [], []
for c in corners():  # all 16 recipes, 10 seeds each: 160 runs
    sign = {p: 2 * c[p] - 1 for p in PARTS}  # -1 off, +1 on
    for seed, acc in enumerate(runs(c)):
        block = [1.0 * (seed == s) for s in range(10)]  # each seed its own baseline
        rows.append(block + [np.prod([sign[p] for p in t]) for t in terms])
        y.append(acc)
x, y = np.array(rows), np.array(y)
beta, rss, *_ = np.linalg.lstsq(x, y, rcond=None)
sigma2 = rss[0] / (len(y) - x.shape[1])
se = np.sqrt(sigma2 * np.diag(np.linalg.inv(x.T @ x)))
print(f"{'term':<18}{'effect':>8}  95% interval  (effect of switching on: 2 x coefficient)")
for t, b, s in zip(terms, beta[10:], se[10:], strict=True):
    lo, hi = 2 * (b - 1.96 * s), 2 * (b + 1.96 * s)
    mark = "" if lo < 0 < hi else "  *"
    print(f"{' x '.join(t):<18}{2 * b:>+8.2f}  [{lo:+.2f}, {hi:+.2f}]{mark}")
print(f"residual sd {np.sqrt(sigma2):.2f} points; * : interval excludes zero")
