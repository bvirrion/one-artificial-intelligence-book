"""Exercise 4: the factorial's ten tests of s04 with Holm's correction for ten comparisons."""
import itertools
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ablate import PARTS, corners, runs  # noqa: E402
from lab.evalstats import holm  # noqa: E402

terms = [(p,) for p in PARTS] + list(itertools.combinations(PARTS, 2))
rows, y = [], []
for c in corners():
    sign = {p: 2 * c[p] - 1 for p in PARTS}
    for seed, acc in enumerate(runs(c)):
        rows.append([1.0 * (seed == s) for s in range(10)]
                    + [np.prod([sign[p] for p in t]) for t in terms])
        y.append(acc)
x, y = np.array(rows), np.array(y)
beta, rss, *_ = np.linalg.lstsq(x, y, rcond=None)
se = np.sqrt(rss[0] / (len(y) - x.shape[1]) * np.diag(np.linalg.inv(x.T @ x)))
p = [2 * (1 - NormalDist().cdf(abs(b / s))) for b, s in zip(beta[10:], se[10:], strict=True)]
keep = holm(p)
for t, b, pv, k in zip(terms, beta[10:], p, keep, strict=True):
    print(f"{' x '.join(t):<18}{2 * b:>+7.2f}  p {pv:.4f}  {'survives' if k else ''}")
print(f"uncorrected p < 0.05: {sum(v < 0.05 for v in p)}; after Holm: {sum(keep)}")
