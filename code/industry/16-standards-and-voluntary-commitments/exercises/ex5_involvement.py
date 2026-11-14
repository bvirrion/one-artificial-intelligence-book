"""Exercise 5: the published third-party reports split by whether the developer took part,
with the developers on each side."""
from collections import defaultdict

from common import step

s = step("s05_third.py")
side = defaultdict(set)
count = defaultdict(int)
for r in s["rows"]:
    count[r["with_developer"]] += 1
    side[r["with_developer"]].update(r["developer"].split(";"))
for k in ("yes", "no", "not stated"):
    print(f"with developer {k:10} {count[k]:2} reports: {', '.join(sorted(side[k]))}")
