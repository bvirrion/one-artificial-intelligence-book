"""Every posting on five public job boards on 2026-11-13, sorted into role families by
title. The table holds counts only; the derive script that made it read the boards."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FAMILIES = ["research scientist", "research engineer", "infrastructure and systems",
            "software engineering", "applied AI and data science", "human data",
            "business and operations", "other"]
SHORT = ["res.sci", "res.eng", "infra", "softw", "applied", "h.data", "bus/ops", "other"]
TECH = FAMILIES[:5]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("jobs_families.csv")
firms = list(dict.fromkeys(r["firm"] for r in rows))
n = {(r["firm"], r["family"]): int(r["postings"]) for r in rows}
print(f"{'':10}" + "".join(f"{s:>8}" for s in SHORT) + f"{'total':>7}{'tech':>6}")
for f in firms + ["all"]:
    row = [sum(n.get((g, x), 0) for g in (firms if f == "all" else [f])) for x in FAMILIES]
    tech = sum(row[:5]) / sum(row)
    print(f"{f:10}" + "".join(f"{v:8}" for v in row) + f"{sum(row):7}{tech:6.0%}")
total = Counter()
for (f, _), v in n.items():
    total[f] += v
big, small = max(total, key=total.get), min(total, key=total.get)
print(f"\n{sum(total.values())} postings, read 2026-11-13; largest board {big}",
      f"with {total[big]}, smallest {small} with {total[small]}")
