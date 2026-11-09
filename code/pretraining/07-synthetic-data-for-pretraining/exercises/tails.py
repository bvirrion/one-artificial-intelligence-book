"""Exercise 6: which bigrams the counted model of s10 loses. The bigram types of generation 0, grouped by their count,
and the share of each group still present in generations 1, 5 and 10."""
import numpy as np
from _step import run

ns = run("s10_counted.py", stop="rng = np.random.default_rng(0)")
counts, sample, ids, N = ns["counts"], ns["sample"], ns["ids"], ns["N"]
rng = np.random.default_rng(0)
first = counts(ids)
alive = {}
c = first
for generation in range(1, 11):
    c = counts(sample(c, N, rng))
    if generation in (1, 5, 10):
        alive[generation] = c > 0
groups = [(1, 1), (2, 3), (4, 15), (16, 10**9)]
print(f"{'count in generation 0':>22}{'types':>8}{'gen 1':>8}{'gen 5':>8}{'gen 10':>8}")
for lo, hi in groups:
    mask = (first >= lo) & (first <= hi)
    label = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10**9 else f"{lo} or more")
    shares = [float((alive[g] & mask).sum() / mask.sum()) for g in (1, 5, 10)]
    print(f"{label:>22}{int(mask.sum()):8,d}" + "".join(f"{s:8.3f}" for s in shares))
new = int(((c > 0) & (first == 0)).sum())
print(f"bigram types in generation 10 that generation 0 never had: {new}")
