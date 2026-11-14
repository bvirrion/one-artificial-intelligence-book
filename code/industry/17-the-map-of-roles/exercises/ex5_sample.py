"""Exercise 5: what twenty postings can tell. Wilson 95% intervals for the hand sample's
agreement and for the pattern's precision, and the sample needed for a margin of 5 points."""
import math

from common import step

s = step("s04_audit.py")
Z = 1.96


def wilson(k, n):
    p = k / n
    mid = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return mid - half, mid + half


c = s["c"]
agree, n = c["yes", "yes"] + c["no", "no"], len(s["sample"])
yes = c["yes", "yes"] + c["yes", "no"]
for name, k, m in [("agreement", agree, n), ("precision", c["yes", "yes"], yes)]:
    lo, hi = wilson(k, m)
    print(f"{name:10} {k}/{m} = {k / m:.0%}, 95% interval {lo:.0%} to {hi:.0%}")
p = agree / n
print(f"postings for a margin of 5 points at p = {p:.2f}: {math.ceil(Z * Z * p * (1 - p) / 0.05 ** 2)}")
