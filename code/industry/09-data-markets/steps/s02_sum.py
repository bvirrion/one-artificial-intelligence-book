"""The quick total: add up every stated value, as a headline about the data market would."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


deals = load("deals.csv")
for d in deals:
    d["value"] = float(d["value_musd"]) if d["value_musd"] else None
    d["term"] = (int(d["term_low"]), int(d["term_high"])) if d["term_low"] else None

stated = [d for d in deals if d["value"] is not None]
for d in stated:
    print(f"{d['licensor']:7} {d['announced']:8} ${d['value']:6.1f}M  {d['value_kind']}")
print(f"total stated: ${sum(d['value'] for d in stated):.1f}M across {len(stated)} figures")
