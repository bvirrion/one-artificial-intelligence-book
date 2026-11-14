"""Chapter 17's infrastructure-and-systems family, split by title into sub-families
(patterns in derive/derive_systems.py; the first that matches wins), by firm."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("jobs_systems.csv")
firms = list(dict.fromkeys(r["firm"] for r in rows))
subs = list(dict.fromkeys(r["subfamily"] for r in rows))
n = Counter()
for r in rows:
    n[r["subfamily"], r["firm"]] += int(r["postings"])
print(f"{'sub-family':36}" + "".join(f"{f[:9]:>10}" for f in firms) + f"{'all':>6}")
for s in sorted(subs, key=lambda s: -sum(n[s, f] for f in firms)):
    k = [n[s, f] for f in firms]
    print(f"{s:36}" + "".join(f"{x:10}" for x in k) + f"{sum(k):6}")
tot = [sum(n[s, f] for s in subs) for f in firms]
print(f"{'all':36}" + "".join(f"{x:10}" for x in tot) + f"{sum(tot):6}")
