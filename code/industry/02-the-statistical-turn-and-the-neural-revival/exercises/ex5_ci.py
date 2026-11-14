"""Exercise 5: a 99.9 % interval from the binomial standard error, sqrt(p(1-p)/n), against the
bootstrap intervals Russakovsky et al. print for six entries of 2012-2014."""
import math

from common import step

s = step("s05_fixed.py")
for r in s["rows"]:
    if r["ci_low"]:
        p, n = r["top5"], int(r["test_images"])
        half = 3.29 * math.sqrt(p * (1 - p) / n)
        print(f"{r['year']} {r['team']:11} {p:.2%}: binomial {p - half:.2%} to {p + half:.2%}, "
              f"printed {float(r['ci_low']):.2%} to {float(r['ci_high']):.2%}")
