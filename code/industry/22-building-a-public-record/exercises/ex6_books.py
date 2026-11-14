"""Exercise 6: the checklist items by book: which books state training details and compute?"""
from collections import Counter

from common import step

s = step("s06_checklist.py")
c, n = Counter(), Counter()
for r in s["rows"]:
    c[r["slug"], r["item"]] += int(r["stated"])
    n[r["slug"], r["item"]] += 1
items = list(s["stated"])[2:]
print(f"{'book':24}" + "".join(f"{i[:18]:>20}" for i in items))
for slug in dict.fromkeys(r["slug"] for r in s["rows"]):
    print(f"{slug:24}" + "".join(f"{c[slug, i]:>15} of {n[slug, i]}" for i in items))
