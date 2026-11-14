"""Notable models by kind of organisation and year, from Epoch AI's categorisation of each
row's organisations: industry only, academia only, both, or other (government, collectives,
unlabelled)."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


models = load("epoch_orgs.csv")
KINDS = ("industry", "academia", "both", "other")


def kind(row):
    cats = {c for c in row["categorization"].split(";") if c}
    if cats == {"Industry"}:
        return "industry"
    if cats == {"Academia"}:
        return "academia"
    return "both" if {"Industry", "Academia"} <= cats else "other"


by_year = {}
for m in models:
    by_year.setdefault(m["date"][:4], Counter())[kind(m)] += 1
print("year  " + "".join(f"{k:>10}" for k in KINDS) + "     total")
for y, c in sorted(by_year.items()):
    print(f"{y}  " + "".join(f"{c[k]:10}" for k in KINDS) + f"{sum(c.values()):10}")
