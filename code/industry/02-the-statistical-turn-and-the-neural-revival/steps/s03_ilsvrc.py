"""The ImageNet challenge's classification results, 2010-2017, from the hand-typed table:
each year's best team on the provided training data, and its error against the year before."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("ilsvrc.csv")
for r in rows:
    r["year"], r["top5"] = int(r["year"]), float(r["top5"])


def winners(rows, outside=False):
    """The best top-5 error of each year, from the entries allowed in the series."""
    best = {}
    for r in rows:
        if r["outside_data"] == "no" or outside:
            best[r["year"]] = min(best.get(r["year"], 1.0), r["top5"])
    return dict(sorted(best.items()))


series = winners(rows)
previous = None
for year, err in series.items():
    change = f"x{err / previous:.2f} of the year before" if previous else ""
    print(f"{year}: top-5 error {err:6.2%}  {change}")
    previous = err
