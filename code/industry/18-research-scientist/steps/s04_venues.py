"""Submissions to and acceptances at the three largest machine-learning conferences, as
their own fact sheets and program chairs state them. Where a sheet gives no submission
count, the stated rate stands in."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def rate(r):
    if r["submissions"] and r["accepted"]:
        return int(r["accepted"]) / int(r["submissions"])
    return float(r["stated_rate"]) / 100 if r["stated_rate"] else None


rows = load("venues.csv")
print(f"{'venue':8}{'year':>5}{'submitted':>11}{'accepted':>10}{'rate':>7}  note")
for r in rows:
    a = rate(r)
    cells = [r["submissions"] or "-", r["accepted"] or "-", f"{a:.1%}" if a else "-"]
    line = f"{r['venue']:8}{r['year']:>5}{cells[0]:>11}{cells[1]:>10}{cells[2]:>7}"
    print(line + (f"  {r['note']}" if r["note"] else ""))
print()
for v in dict.fromkeys(r["venue"] for r in rows):
    for col in ("submissions", "accepted"):
        got = [r for r in rows if r["venue"] == v and r[col]]
        if len(got) > 1:
            k = int(got[-1][col]) / int(got[0][col])
            years = int(got[-1]["year"]) - int(got[0]["year"])
            print(f"{v:8} {col:12} {got[0]['year']}-{got[-1]['year']}: x{k:.2f},",
                  f"{k ** (1 / years) - 1:.0%} a year")
