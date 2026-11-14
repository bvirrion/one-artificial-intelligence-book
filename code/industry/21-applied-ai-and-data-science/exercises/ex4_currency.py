"""Exercise 4: undo the pooled comparison one step at a time. Medians of first stated ranges
for each family: all of them; dollars only; dollars for the three states only."""
from collections import Counter

from common import step

s = step("s03_ranges.py")
rows = s["load"]("jobs_pay_bands.csv")


def median(family, keep):
    b = Counter()
    for r in rows:
        if r["rule"] == "first stated" and r["family"] == family and keep(r):
            b[int(r["band_k"])] += int(r["postings"])
    return s["quantile"](b, .5)


rules = {"all": lambda r: True, "dollars": lambda r: r["currency"] == "USD",
         "three states": lambda r: r["tier"] == "SF, NY, Seattle" and r["currency"] == "USD"}
print(f"{'family':30}" + "".join(f"{k:>14}" for k in rules))
for f in s["FAMILIES"]:
    print(f"{f:30}" + "".join(f"{median(f, k):14}" for k in rules.values()))
