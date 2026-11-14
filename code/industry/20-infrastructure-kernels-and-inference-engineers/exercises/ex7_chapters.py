"""Exercise 7: which chapters of Books 7, 8 and 10 do the synonyms send the three core
sub-families' missed sentences to?"""
from collections import Counter

from common import step

s = step("s03_synonyms.py")
chap = {r["term"]: (r["book"], r["chapter"]) for r in s["load"]("systems_synonyms.csv")}
by, used = Counter(), set()
for r in s["load"]("jobs_systems_rescue.csv"):
    if r["subfamily"] in s["SUBS"]:
        by[chap[r["synonym"]]] += int(r["sentences"])
        used.add(r["synonym"])
for (b, c), k in by.most_common(10):
    print(f"Book {b:3} ch. {c[:54]:54} {k:4}")
print(f"{len(used)} of {len(chap)} synonym rows used; unused:", ", ".join(sorted(set(chap) - used)))
