"""Exercise 5: the plan's gross margin as the spread of usage grows with the median fixed, simulated
and from the lognormal's mean, median * exp(sigma^2 / 2); and the spread at which the plan breaks even."""
import math

from common import step

s = step("s05_tail.py")
for sigma in (1.0, 1.4, 1.8, 1.9, 2.2):
    tokens = s["usage"](sigma=sigma)
    _, rev, cost = s["band"](tokens, 0, 100)
    mean_cost = s["MEDIAN"] * math.exp(sigma**2 / 2) / 1e6 * s["COST"]
    print(f"sigma {sigma}: simulated margin {s['gross_margin'](rev, cost):7.1%},"
          f" from the mean {1 - mean_cost / s['PRICE']:7.1%}")
median_cost = s["MEDIAN"] / 1e6 * s["COST"]
even = math.sqrt(2 * math.log(s["PRICE"] / median_cost))
print(f"break-even spread: sigma = {even:.3f}")
