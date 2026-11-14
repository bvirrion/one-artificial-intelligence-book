"""Count the lawsuits per year and per developer sued: one row of the table, one lawsuit."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/cases.csv").open(encoding="utf8")))
complaints = [r for r in rows if r["kind"] == "complaint"]

by_year = Counter(r["filed"] for r in complaints)
by_developer = Counter(d for r in complaints for d in r["developers"].split(";"))
years = sorted(by_year.items())
print("lawsuits filed per year:", ", ".join(f"{y}: {n}" for y, n in years))
print("lawsuits per developer:")
for developer, n in by_developer.most_common():
    print(f"  {developer:18} {n:3d}")
print(f"total: {len(complaints)} lawsuits against AI developers")
