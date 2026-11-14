import numpy as np
from desk import EFFECT, LAUNCH, desk
from lab.evalstats import unpaired_diff
from scipy.stats import norm

LENGTHS = (4, 8, 13, 26, 39)
z = norm.ppf(0.975)
se, below = {n: [] for n in LENGTHS}, {n: [] for n in LENGTHS}
for seed in range(400):  # the same desk, 400 draws of its tickets
    tickets, joined, held = desk(seed=seed)
    known = joined < LAUNCH
    for weeks in LENGTHS:
        rate = tickets[known, LAUNCH:LAUNCH + weeks].sum(1) / weeks
        holdout = rate[held[known]]
        iv = unpaired_diff(rate[~held[known]], holdout).interval
        se[weeks].append(iv.se / holdout.mean())  # relative to the holdout's mean
        below[weeks].append(iv.high < 0)
for weeks in LENGTHS:
    s = np.mean(se[weeks])
    power, smallest = norm.sf(z - EFFECT / s), (z + norm.ppf(0.8)) * s
    print(f"{weeks:2} weeks: relative se {s:.3f}; power for 0.08 {power:.2f}, simulated "
          f"{np.mean(below[weeks]):.2f}; seen 80 % of the time: {smallest:.3f}")
