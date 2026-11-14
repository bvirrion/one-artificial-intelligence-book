"""Exercise 8: the doctorate categories of research scientists against research engineers."""
from common import step

s = step("s03_phd_fixed.py")
for x in s["FAMILIES"]:
    rows = [r for r in s["phd"] if r["family"] == x and r["category"] in s["ORDER"]]
    n = sum(int(r["postings"]) for r in rows)
    got = {k: sum(int(r["postings"]) for r in rows if r["category"] == k) for k in s["ORDER"]}
    asked = n - got["none"]
    print(f"{x:20} {n:3} postings; doctorate named as asked in {asked} ({asked / n:.0%});",
          ", ".join(f"{k} {v}" for k, v in got.items() if v and k != "none"))
