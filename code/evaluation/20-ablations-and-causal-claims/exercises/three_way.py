"""Exercise 8: the factorial with every interaction up to the four-way: which terms' intervals
exclude zero, and how many would by chance alone?"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ablate import PARTS, corners, runs  # noqa: E402

terms = [t for k in range(1, 5) for t in itertools.combinations(PARTS, k)]
rows, y = [], []
for c in corners():
    sign = {p: 2 * c[p] - 1 for p in PARTS}
    for seed, acc in enumerate(runs(c)):
        rows.append([1.0 * (seed == s) for s in range(10)]
                    + [np.prod([sign[p] for p in t]) for t in terms])
        y.append(acc)
x, y = np.array(rows), np.array(y)
beta, rss, *_ = np.linalg.lstsq(x, y, rcond=None)
sigma = np.sqrt(rss[0] / (len(y) - x.shape[1]))
se = sigma * np.sqrt(np.diag(np.linalg.inv(x.T @ x)))
out = 0
for t, b, s in zip(terms, beta[10:], se[10:], strict=True):
    flag = abs(b) > 1.96 * s
    out += flag
    if len(t) > 2 or flag:
        print(f"{' x '.join(t):<34}{2 * b:>+7.2f}  [{2 * (b - 1.96 * s):+.2f}, "
              f"{2 * (b + 1.96 * s):+.2f}]{'  *' if flag else ''}")
print(f"residual sd {sigma:.2f}; {out} of {len(terms)} intervals exclude zero; "
      f"expected by chance if all were zero: {0.05 * len(terms):.2f}")
