"""Exercise 3: the share of each year's rows that name more than one organisation, from 2015."""
from common import step

s = step("s03_aliases.py")
for y in [str(y) for y in range(2015, 2027)]:
    rows = [m for m in s["models"] if m["date"].startswith(y)]
    multi = sum(len([n for n in m["organization"].split(";") if n]) > 1 for m in rows)
    print(f"{y}: {multi:3} of {len(rows):3} rows name several organisations ({100 * multi / len(rows):4.1f}%)")
