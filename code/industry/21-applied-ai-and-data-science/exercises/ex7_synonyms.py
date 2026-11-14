"""Exercise 7: how much of the synonyms' gain rests on 'customers' and 'production systems',
the two words most applied sentences use (a missed sentence can count for both)."""
from collections import Counter

from common import step

s = step("s06_books.py")
lines = s["lines"]
rescue = Counter()
for r in s["load"]("jobs_applied_rescue.csv"):
    rescue[r["subfamily"], r["synonym"]] += int(r["sentences"])
for sub in dict.fromkeys(x for x, _ in lines):
    n, kw, syn = (lines[sub, m] for m in ("sentences", "keyword table", "with synonyms"))
    two = rescue[sub, "customers"] + rescue[sub, "production systems"]
    print(f"{sub:32} table {kw / n:4.0%}  synonyms {syn / n:4.0%}  gain {syn - kw:4};"
          f" customers, production {two:4}")
