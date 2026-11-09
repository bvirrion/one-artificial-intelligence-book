"""The weekend problem: a canary plan for a service of 20 requests a second, a probe-judged pass rate of 80 % and a
drop of 5 % (to 76 %) to catch 9 times in 10, with a false alarm at most once in 100 rollouts."""
from statistics import NormalDist

import numpy as np

RATE, GOOD, DROP, ALPHA, POWER = 20.0, 0.80, 0.05, 0.01, 0.90
BAD = GOOD * (1 - DROP)
Z_A, Z_B = NormalDist().inv_cdf(1 - ALPHA), NormalDist().inv_cdf(POWER)
rng = np.random.default_rng(17)


def needed(share):  # canary requests, with the control's (1 - share) / share times as many
    ratio = share / (1 - share)  # canary requests per control request
    spread = BAD * (1 - BAD) + GOOD * (1 - GOOD) * ratio
    return (Z_A + Z_B) ** 2 * spread / (GOOD - BAD) ** 2


def simulate(share, seconds, new, trials=20000):  # how often the one-sided test at the end alarms
    n = RATE * seconds
    na, nb = round(n * share), round(n * (1 - share))
    a, b = rng.binomial(na, new, trials), rng.binomial(nb, GOOD, trials)
    pool = (a + b) / (na + nb)
    return ((b / nb - a / na) / np.sqrt(pool * (1 - pool) * (1 / na + 1 / nb)) > Z_A).mean()


print("Part I: the canary requests needed, control unlimited: "
      f"{(Z_A + Z_B) ** 2 * BAD * (1 - BAD) / (GOOD - BAD) ** 2:,.0f}")
print("Part II: share  canary requests  duration  extra failures served by the canary")
plans = {}
for share in (0.01, 0.05, 0.10, 0.25, 0.50):
    n = needed(share)
    plans[share] = n / share / RATE
    print(f"         {share:4.0%}  {n:15,.0f}  {plans[share] / 60:6.1f} min  {n * (GOOD - BAD):8.0f}")
share = 0.05
seconds = plans[share]
print(f"Part III: the 5 % plan, {seconds / 60:.1f} min, simulated: detects the drop "
      f"{simulate(share, seconds, BAD):.1%}, alarms on itself {simulate(share, seconds, GOOD):.2%}")
night = 0.3  # the night's rate as a share of the day's
print(f"Part IV: at night, {RATE * night:.0f} requests a second, the same plan takes "
      f"{seconds / night / 60:.1f} min; a 25 % canary at night {plans[0.25] / night / 60:.1f} min")
