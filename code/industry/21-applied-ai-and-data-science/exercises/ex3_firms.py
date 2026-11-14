"""Exercise 3: what share of each firm's postings is applied, and how each firm's applied
postings split by sub-family."""
from collections import Counter

from common import step

s = step("s01_applied.py")
total = Counter()
for r in s["load"]("jobs_families.csv"):
    total[r["firm"]] += int(r["postings"])
n = s["n"]
for f in s["FIRMS"]:
    applied = sum(n[x, f] for x in s["subs"])
    top = max(s["subs"], key=lambda x: n[x, f])
    print(f"{f:10} applied {applied:4} of {total[f]:4} ({applied / total[f]:4.0%})"
          + (f"; largest: {top} {n[top, f]}" if applied else ""))
