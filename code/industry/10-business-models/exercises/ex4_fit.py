"""Exercise 4: how much the fitted decline at a fixed capability depends on its points: the fit on
all six, leaving each out in turn, and the two end points alone."""
import math

from common import step

s = step("s02_decline.py")
pts, fixed = s["pts"], s["fixed"]
print(f"all six: {s['factor_per_year'](pts):.1f}x a year")
for i, r in enumerate(fixed):
    rest = pts[:i] + pts[i + 1:]
    print(f"  without {r['model']:25} {s['factor_per_year'](rest):6.1f}x a year")
(x0, p0), (x1, p1) = pts[0], pts[-1]
k = (p0 / p1) ** (1 / (x1 - x0))
print(f"end points only: {k:.1f}x a year, halves in {s['halving_months'](k):.1f} months")
print(f"first three points: {s['factor_per_year'](pts[:3]):.1f}x a year;"
      f" last three: {s['factor_per_year'](pts[3:]):.1f}x a year")
print(f"total fall over the span: {p0 / p1:.0f}x in {x1 - x0:.2f} years ({math.log2(p0 / p1):.1f} halvings)")
