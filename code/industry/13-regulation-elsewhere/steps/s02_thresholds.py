"""Every number about training compute in the texts of s01, with what it counts, the comparison
the text uses, and every other condition the same sentence or definition attaches to it."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


thresholds = load("thresholds.csv")
for t in thresholds:
    t["flop"] = float(t["flop"])
    t["revenue_usd"] = float(t["revenue_usd"]) if t["revenue_usd"] else None

for t in sorted(thresholds, key=lambda t: t["flop"]):
    print(f"{t['op']:>2} {t['flop']:.0e}  {t['instrument']:37} {t['provision']}")
    print(f"           counts: {t['counts']}")
    if t["revenue_usd"]:
        print(f"           'large' if revenue above ${t['revenue_usd'] / 1e6:.0f}M")
    for c in filter(None, t["other"].split("; ")):
        print(f"           and: {c}")
numbers = sorted({t["flop"] for t in thresholds})
print("\ndistinct numbers:", ", ".join(f"{n:.0e}" for n in numbers), "| provisions:", len(thresholds))
