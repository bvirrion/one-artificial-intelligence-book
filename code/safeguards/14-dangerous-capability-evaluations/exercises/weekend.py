"""Weekend problem: sizing an uplift study. Participants per arm for a stated uplift and power,
the smallest uplift a study of a given size can see, and the price of testing several steps."""
import math

import _path  # noqa: F401
from s10_power import per_arm, simulated_power
from scipy import optimize, stats

P0, ALPHA = 0.25, 0.05
for p1 in (0.30, 0.35, 0.40, 0.50):
    print(f"uplift {p1 - P0:.2f}: {per_arm(P0, p1):4} per arm for 80 %, {per_arm(P0, p1, power=0.9):4} for 90 %")


def power(n, p1, alpha=ALPHA):
    se = math.sqrt((P0 * (1 - P0) + p1 * (1 - p1)) / n)
    return stats.norm.sf(stats.norm.ppf(1 - alpha / 2) - (p1 - P0) / se)


for n in (15, 40, 152):
    p1 = optimize.brentq(lambda p, n=n: power(n, p) - 0.8, P0 + 1e-6, 0.999)
    print(f"{n:3} per arm: smallest uplift seen with 80 % power {p1 - P0:.3f}")
for steps in (1, 4):
    print(f"{steps} step(s) tested at alpha {ALPHA / steps:.4f}:"
          f" {per_arm(P0, 0.40, alpha=ALPHA / steps)} per arm")
print(f"check by simulation at 152 per arm: {simulated_power(152):.3f}")
