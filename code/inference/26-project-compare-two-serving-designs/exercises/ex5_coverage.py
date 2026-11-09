"""Exercise 5: how often a 95 % interval from six pairs holds the true difference: the
percentile bootstrap of s08 against Student's t, on pairs drawn from a known law."""
import numpy as np
from common import step
from scipy.stats import t as student

P = step("s08_paired")
rng, true, sd, trials = np.random.default_rng(5), 0.05, 0.08, 2000
for pairs in (3, 6, 12, 24):
    boot = tee = 0
    for _ in range(trials):
        d = rng.normal(true, sd, pairs)
        _, lo, hi = P["interval"](d, draws=2000, seed=int(rng.integers(1 << 30)))
        boot += lo <= true <= hi
        half = student.ppf(0.975, pairs - 1) * d.std(ddof=1) / np.sqrt(pairs)
        tee += abs(d.mean() - true) <= half
    print(f"{pairs:2} pairs: bootstrap holds it {boot / trials:.1%}, Student's t {tee / trials:.1%}")
