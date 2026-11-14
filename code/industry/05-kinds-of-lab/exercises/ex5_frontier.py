"""Exercise 5: Epoch's frontier flag (top 5 by training compute at release) by lab and year from 2020,
and the share of each lab's rows from 2023 that carry no compute estimate at all."""
from collections import Counter

from common import step

s = step("s06_publish.py")
for y in [str(y) for y in range(2020, 2027)]:
    c = Counter(lab for m in s["models"] if m["date"].startswith(y) and m["frontier"] == "yes"
                for lab in s["labs"](m))
    print(f"{y}: " + ", ".join(f"{lab} {n}" for lab, n in c.most_common()))
for lab in s["LABS"]:
    rows = [m for m in s["models"] if m["date"] >= "2023" and lab in s["labs"](m)]
    missing = sum(not m["compute"] for m in rows)
    print(f"{lab:16} {missing:3} of {len(rows):3} rows from 2023 have no compute estimate")
