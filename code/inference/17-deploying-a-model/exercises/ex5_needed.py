"""Canary requests needed to see a drop 9 times in 10 at a 5 % false-alarm rate, and the time it takes."""
from statistics import NormalDist

GOOD, ALPHA, POWER, SHARE = 0.80, 0.05, 0.90, 0.05
Z = NormalDist().inv_cdf(1 - ALPHA) + NormalDist().inv_cdf(POWER)
print("drop   canary requests (control unlimited)  at 1 request/s  at 100 requests/s")
for drop in (0.02, 0.05, 0.10, 0.20):
    bad = GOOD * (1 - drop)
    need = Z**2 * bad * (1 - bad) / (GOOD - bad) ** 2  # the control so large its rate is known
    hours = need / SHARE / 3600
    print(f"{drop:4.0%}   {need:36,.0f}  {hours:11.1f} h  {hours * 60 / 100:14.1f} min")
