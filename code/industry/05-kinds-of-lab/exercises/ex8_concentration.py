"""Exercise 8: how concentrated the notable models of each year are among labs (aliases applied,
fractional credit): the top five labs' share and the Herfindahl index (sum of squared shares)."""
from collections import Counter

from common import step

s = step("s03_aliases.py")
for y in [str(y) for y in range(2017, 2027)]:
    frac = Counter()
    rows = [m for m in s["models"] if m["date"].startswith(y)]
    for m in rows:
        ls = s["labs"](m) or {"(none)"}
        for lab in ls:
            frac[lab] += 1 / len(ls)
    shares = sorted((v / len(rows) for v in frac.values()), reverse=True)
    top = ", ".join(lab for lab, _ in frac.most_common(2))
    print(f"{y}: {len(rows):3} models, {len(frac):3} labs, top five {100 * sum(shares[:5]):4.1f}%, "
          f"HHI {sum(x * x for x in shares):.3f}  ({top})")
