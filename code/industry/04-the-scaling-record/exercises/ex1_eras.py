"""Exercise 1: the doubling time fitted on 2010-2015 and on 2016-2026 separately."""
from common import step

s = step("s05_trend.py")
for a, b in (("2010", "2016"), ("2016", "2027")):
    sub = [r for r in s["rows"] if a <= r["date"] < b]
    print(f"{a}-{int(b) - 1}: {len(sub)} models, doubles every {s['doubling_months'](sub):.1f} months")
