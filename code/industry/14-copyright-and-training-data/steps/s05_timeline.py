"""The record by year: complaints filed, proceedings opened, and rulings made, with the
side each ruling favoured; the chart of this chapter draws the same counts."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


cases, rulings = load("cases.csv"), load("rulings.csv")
filed = Counter(int(c["filed"]) for c in cases if c["kind"] == "complaint")
opened = Counter(int(c["filed"]) for c in cases if not c["into"])
ruled = Counter((int(r["date"][:4]), r["for"]) for r in rulings)
print("year  complaints  proceedings  rulings  for defendant  for plaintiff  mixed")
for year in range(2020, 2027):
    sides = [ruled[year, s] for s in ("defendant", "plaintiff", "mixed")]
    print(f"{year}  {filed[year]:10d}  {opened[year]:11d}  {sum(sides):7d}  {sides[0]:13d}"
          f"  {sides[1]:13d}  {sides[2]:5d}")
proceeding = {c["id"]: c["into"] or c["id"] for c in cases}
start = {}
for c in cases:
    if c["kind"] == "complaint":
        p = proceeding[c["id"]]
        start[p] = min(start.get(p, 9999), int(c["filed"]))
first = {}
for r in sorted(rulings, key=lambda r: r["date"]):
    first.setdefault(proceeding[r["case"]], int(r["date"][:4]))
waits = sorted(first[p] - start[p] for p in first)
print(f"\ncalendar years from first complaint to first ruling read here: {waits}")
print(f"proceedings with no ruling read here: {len(start) - len(first)} of {len(start)}")
