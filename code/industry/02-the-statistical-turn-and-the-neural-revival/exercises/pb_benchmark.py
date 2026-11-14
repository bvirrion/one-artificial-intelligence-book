"""Weekend problem: the benchmark that ended an argument, from data/industry/ilsvrc.csv. Standard
errors assume independent errors on independent images (binomial); Part II asks what that misses."""
import math

from common import step

s = step("s05_fixed.py")
w = s["winners"](s["rows"])
by = {}
for r in s["rows"]:
    if r["outside_data"] == "no":
        by.setdefault(r["year"], {})[r["place"]] = (r["top5"], int(r["test_images"]))


def gap_se(year):
    (a, n), (b, _) = by[year]["1"], by[year]["2"]
    return b - a, math.sqrt(a * (1 - a) / n), math.sqrt(b * (1 - b) / n), math.sqrt((a * (1 - a) + b * (1 - b)) / n)


print("Part I")
for year in sorted(by):
    g, *_ = gap_se(year)
    print(f"  {year}: gap {100 * g:5.2f} points, {g / by[year]['2'][0]:5.1%} of the runner-up's error")
print(f"  2011 to 2012 the winner fell {100 * (w[2011] - w[2012]):.2f} points, {1 - w[2012] / w[2011]:.1%}; "
      f"2012 runner-up {100 * by[2012]['2'][0]:.2f} against 2011 winner {100 * w[2011]:.2f}")
print("Part II")
for year in (2012, 2015):
    g, sa, sb, sg = gap_se(year)
    print(f"  {year}: standard errors {100 * sa:.3f} and {100 * sb:.3f} points, of the gap {100 * sg:.3f}; "
          f"gap = {g / sg:.1f} standard errors")
print("Part III")
for p in (0.25, 0.10, 0.03):
    n = math.ceil(2 * p * (1 - p) * (1.96 / 0.01) ** 2)
    print(f"  error near {p:.0%}: a 1-point gap is 1.96 standard errors at n = {n:,}")
half = 1.96 * math.sqrt(2 * 0.051 * 0.949 / 1500)
print(f"  1,500 images at 5.1%: smallest gap at 1.96 standard errors {100 * half:.2f} points")
print("Part IV")
print(f"  halving time {s['halving_time'](w):.2f} years; 2012 to 2017 the error fell x{w[2012] / w[2017]:.1f}")
