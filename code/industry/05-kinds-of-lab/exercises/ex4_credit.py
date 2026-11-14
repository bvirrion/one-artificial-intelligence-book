"""Exercise 4: full against fractional credit for rows with several labs, 2023: each lab gets 1, or
1/k of a row naming k labs."""
from collections import Counter

from common import step

s = step("s03_aliases.py")
full, frac = Counter(), Counter()
for m in s["year"]:
    ls = s["labs"](m)
    for lab in ls:
        full[lab] += 1
        frac[lab] += 1 / len(ls)
for lab, n in full.most_common(6):
    print(f"{lab:22} full {n:3}   fractional {frac[lab]:5.1f}")
print(f"total credit: full {sum(full.values())}, fractional {sum(frac.values()):.0f}, rows {len(s['year'])}")
