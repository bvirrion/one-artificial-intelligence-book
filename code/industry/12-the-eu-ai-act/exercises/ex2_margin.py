"""Exercise 2: each stated compute's distance to the presumption, in factors and in doublings,
and the months those doublings take at chapter 4's doubling time of 5.7 months."""
import math

from common import step

s = step("s03_threshold.py")
for r in s["rows"]:
    if r["stated_flop"]:
        c = float(r["stated_flop"])
        doublings = math.log2(s["PRESUMPTION"] / c)
        print(f"{r['model']:15} x{s['PRESUMPTION'] / c:7.2f}  {doublings:+6.2f} doublings"
              f"  {doublings * 5.7:+6.1f} months")
