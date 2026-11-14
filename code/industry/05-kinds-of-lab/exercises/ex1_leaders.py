"""Exercise 1: the organisation with most notable models each year from 2019, by plain name and by
lab (aliases applied, rows split)."""
from collections import Counter

from common import step

s = step("s03_aliases.py")
for y in [str(y) for y in range(2019, 2027)]:
    rows = [m for m in s["models"] if m["date"].startswith(y)]
    plain = Counter(m["organization"] for m in rows).most_common(1)[0]
    lab = Counter(lab for m in rows for lab in s["labs"](m)).most_common(1)[0]
    flag = "" if plain[0] == lab[0] else "  <- differs"
    print(f"{y}: plain {plain[0][:22]:22} {plain[1]:3}   lab {lab[0][:18]:18} {lab[1]:3}{flag}")
