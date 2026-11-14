"""The headline annual total a recruiter quotes: salary plus the grant divided by its
years. It treats both offers as one, because it ignores the cliff and whether the shares
can be sold."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def headline(o):
    return int(o["salary"]) + int(o["grant"]) / int(o["years"])


offers = {r["offer"]: r for r in load("offers.csv")}
for name, o in offers.items():
    per_year = int(o["grant"]) // int(o["years"])
    print(f"{name:10} salary {int(o['salary']):>9,}  equity a year {per_year:>9,}"
          f"  headline {headline(o):>11,.0f}")
same = len({headline(o) for o in offers.values()}) == 1
print("verdict:", "the same offer" if same else "different offers")
