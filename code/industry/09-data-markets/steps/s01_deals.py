"""Data licensing deals as their parties or their filings state them: who licensed to whom,
when, and the value and term where one is stated. No press estimates."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


deals = load("deals.csv")
for d in deals:
    d["value"] = float(d["value_musd"]) if d["value_musd"] else None
    d["term"] = (int(d["term_low"]), int(d["term_high"])) if d["term_low"] else None

for d in deals:
    value = f"${d['value']:6.1f}M" if d["value"] is not None else "   none  "
    term = f"{d['term'][0]}-{d['term'][1]} yr" if d["term"] else "no term"
    print(f"{d['announced']:10} {d['licensor']:17} -> {d['licensee']:21} {value} {term:8}"
          f" {d['source_kind']}")
print(f"{sum(d['value'] is not None for d in deals)} of {len(deals)} state a value")
