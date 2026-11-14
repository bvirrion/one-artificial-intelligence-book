from math import ceil, sqrt
from statistics import NormalDist, mean, stdev

from recipe import NEW, runs

CONTROL = {**NEW, "warmup": 0}
new, control = runs(NEW, range(10)), runs(CONTROL, range(10))
diffs = [a - b for a, b in zip(new, control, strict=True)]
sd, effect = stdev(diffs), mean(diffs)  # one seed's paired difference; the size s04 measured
z, floor = NormalDist().inv_cdf, 0.001  # the prediction's floor: 0.1 point
print(f"sd of a paired difference: {100 * sd:.2f} points")
need = ceil(((z(0.975) + z(0.80)) * sd / effect) ** 2)
print(f"seeds to see +{100 * effect:.2f} points at 80% power (two-sided 5%): {need}")


def power(n, true, rule):
    """Chance that n paired seeds give an interval that passes the rule (normal approx.)."""
    se = sd / sqrt(n)
    if rule == "above 0":  # the interval's lower end above 0: an effect is seen
        return 1 - NormalDist(true, se).cdf(z(0.975) * se)
    return NormalDist(true, se).cdf(floor - z(0.975) * se)  # upper end below the floor


print(f"{'seeds':>6}{'sees the effect':>17}{'refutes >= 0.1 if 0':>21}")
for n in (5, 10, 20, 40, 80, 160):
    print(f"{n:>6}{power(n, effect, 'above 0'):>17.2f}{power(n, 0.0, 'below floor'):>21.2f}")
