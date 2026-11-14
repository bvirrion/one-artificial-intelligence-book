"""The same count with each line read in its place: a doctorate under a required list;
offered with an alternative (a master's, another degree, equivalent experience); under an
unmarked list; preferred; or not asked for at all, which includes lines about a doctorate a
candidate might pursue later. A posting takes the strongest of its lines."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FAMILIES = ["research scientist", "research engineer"]
ORDER = ["required", "or equivalent", "unmarked", "preferred", "none"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


phd = load("jobs_phd.csv")
firms = list(dict.fromkeys(r["firm"] for r in load("jobs_families.csv")))
for i, x in enumerate(FAMILIES):
    if i:
        print()
    print(f"{x:20}" + "".join(f"{k:>14}" for k in ORDER))
    col = {k: 0 for k in ORDER}
    for f in firms:
        mine = [r for r in phd if r["firm"] == f and r["family"] == x]
        got = {k: sum(int(r["postings"]) for r in mine if r["category"] == k)
               for k in ORDER}
        if sum(got.values()):
            print(f"  {f:18}" + "".join(f"{got[k]:14}" for k in ORDER))
        col = {k: col[k] + got[k] for k in ORDER}
    n = sum(col.values())
    print(f"  {'all':18}" + "".join(f"{col[k]:14}" for k in ORDER))
    print(f"  {'share':18}" + "".join(f"{col[k] / n:14.0%}" for k in ORDER))
