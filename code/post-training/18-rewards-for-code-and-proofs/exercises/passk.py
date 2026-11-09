"""Exercise 5: pass@k of the supervised policy on dbl from 5,000 samples, by the unbiased estimator of Chen et al.
(2021) and by plugging the pass rate into 1 - (1 - p)^k."""
from math import comb

from lab import tinycode as tc

N = 5000
for seed in (1, 2, 3):
    progs, _ = tc.write_programs(tc.code_policy(400, seed), "dbl", N, seed=5)
    c = sum(tc.kind("dbl", p) == "correct" for p in progs)
    cells = []
    for k in (1, 10, 100, 1000):
        unbiased = 1 - comb(N - c, k) / comb(N, k)
        plug = 1 - (1 - c / N) ** k
        cells.append(f"k={k}: {unbiased:.3f} vs {plug:.3f}")
    print(f"seed {seed}: {c} of {N} correct;  " + ";  ".join(cells))
