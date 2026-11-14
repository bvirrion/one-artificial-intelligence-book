"""Exercise 6: the two occupations' wage percentiles side by side. Where do they differ, and what
can a national occupation say about pay at five firms?"""
from common import step

s = step("s05_occupation.py")
v, (a, b) = s["v"], s["occ"]
for m in ("annual wage 10th percentile", "annual wage median", "annual wage 90th percentile"):
    x, y = v[a, m], v[b, m]
    print(f"{m[12:]:16} developers ${x:,}  research scientists ${y:,}  difference {y / x - 1:+.1%}")
print(f"spread, 90th minus 10th: developers ${v[a, m] - v[a, 'annual wage 10th percentile']:,},",
      f"research scientists ${v[b, m] - v[b, 'annual wage 10th percentile']:,}")
