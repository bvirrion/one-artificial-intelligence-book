"""Each stated value put on one footing: a value a year where the term is stated, and the
others kept apart with the reason they cannot be compared."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


deals = load("deals.csv")
for d in deals:
    d["value"] = float(d["value_musd"]) if d["value_musd"] else None
    d["term"] = (int(d["term_low"]), int(d["term_high"])) if d["term_low"] else None


def per_year(d):
    """A contract value spread evenly over its term: a range when the term is a range."""
    low, high = d["term"]
    return d["value"] / high, d["value"] / low


for d in deals:
    if d["value"] is None:
        continue
    if d["term"]:
        low, high = per_year(d)
        print(f"{d['licensor']:7} ${low:5.1f}M to ${high:5.1f}M a year over {d['term'][0]}-"
              f"{d['term'][1]} years")
    else:
        print(f"{d['licensor']:7} ${d['value']:5.1f}M in {d['announced']}, term not stated:"
              f" kept apart\n        ({d['value_kind']})")
