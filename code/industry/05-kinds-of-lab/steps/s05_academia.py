"""Industry's share of notable models by year under two rules (industry alone; any industry
organisation, collaborations included), beside the AI Index's published shares."""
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
index = {r["year"]: r for r in load("ai_index.csv") if "share" in r["measure"]}
for y in ("2023", "2024", "2025"):
    c, n = by_year[y], sum(by_year[y].values())
    alone, any_ind = 100 * c["industry"] / n, 100 * (c["industry"] + c["both"]) / n
    r = index[y]
    of = "frontier models" if "frontier" in r["measure"] else "notable models"
    share = f"{r['qualifier']} {r['value']}%".strip()
    print(f"{y}: {n:3} models, industry alone {alone:4.1f}%, "
          f"with collaborations {any_ind:4.1f}%")
    print(f"      AI Index ({r['report']} report): {share} of {of}")
