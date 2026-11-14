"""Exercise 2: the share of research-scientist postings that 'require a doctorate' under
definitions from strict to loose."""
from common import step

s = step("s03_phd_fixed.py")
rs = [r for r in s["phd"] if r["family"] == "research scientist"]
n = sum(int(r["postings"]) for r in rs if r["category"] in s["ORDER"])
got = {k: sum(int(r["postings"]) for r in rs if r["category"] == k) for k in s["ORDER"]}
named = sum(int(r["postings"]) for r in rs if r["category"] == "names a doctorate")
steps = [("required list only", ["required"]),
         ("+ unmarked lists", ["required", "unmarked"]),
         ("+ accepted with an alternative", ["required", "unmarked", "or equivalent"]),
         ("+ preferred", ["required", "unmarked", "or equivalent", "preferred"])]
for name, ks in steps:
    k = sum(got[x] for x in ks)
    print(f"{name:32} {k:3} of {n}  {k / n:5.0%}")
print(f"{'any line naming a doctorate':32} {named:3} of {n}  {named / n:5.0%}")
