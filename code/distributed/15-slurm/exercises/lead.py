"""Weekend problem: the signal lead. A save takes S seconds, lognormal with median 40 s and sigma 0.5; the warning
must leave time to finish the current step (up to 2 s) and the save before the limit."""
import math

import numpy as np
from scipy.stats import norm
from segments import plan

MEDIAN, SIGMA, STEP = 40.0, 0.5, 2.0


def lost(lead, n=200_000, seed=0):
    """P(the save is not finished at the limit), simulated: the rest of a step, then a save."""
    rng = np.random.default_rng(seed)
    total = STEP * rng.random(n) + MEDIAN * np.exp(SIGMA * rng.standard_normal(n))
    return (total > lead).mean()


def rule(eps):
    """The signal lead rule: one full step plus the save time's (1 - eps) quantile."""
    return STEP + MEDIAN * math.exp(SIGMA * norm.ppf(1 - eps))


for eps in (1e-2, 1e-3, 1e-4):
    lead = rule(eps)
    print(f"eps {eps:g}: lead {lead:6.1f} s, simulated P(lost save) {lost(lead):.5f}")
print(f"the default lead of 60 s: P(lost save) {lost(60.0):.3f}")
mean = MEDIAN * math.exp(SIGMA**2 / 2)
print(f"a lead from the mean save, {STEP + mean:.1f} s: P(lost save) {lost(STEP + mean):.3f}")
for lead in (60.0, rule(1e-3)):
    n, wall, _ = plan(work=30 * 24, limit=24, startup=0.25, lead=lead / 3600, queue=2)
    print(f"lead {lead:5.1f} s, 24-hour limit: {n} segments, {wall / 24:.2f} days for 30 days of training")
