"""Exercise 5: for each proceeding, the year of its first complaint and the date of its first
ruling read here; and those with none."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


cases, rulings = load("cases.csv"), load("rulings.csv")
names = {c["id"]: c["case"] for c in cases}
proceeding = {c["id"]: c["into"] or c["id"] for c in cases}
start = {}
for c in cases:
    if c["kind"] == "complaint":
        p = proceeding[c["id"]]
        start[p] = min(start.get(p, 9999), int(c["filed"]))
first = {}
for r in sorted(rulings, key=lambda r: r["date"]):
    first.setdefault(proceeding[r["case"]], r["date"])
for p in sorted(start, key=lambda p: (first.get(p, "9999"), p)):
    print(f"{names[p]:28} first complaint {start[p]}  first ruling {first.get(p, 'none read')}")
