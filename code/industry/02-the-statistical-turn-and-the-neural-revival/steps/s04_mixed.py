"""A series as a hurried table builds it: the official top-5 error every year, except 2012,
filled from the first figure in the winning paper's abstract. One cell, two mistakes."""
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
paper = load("headline.csv")[0]
series[2012] = float(paper["error"])  # the abstract's first number
print(f"2012 taken from: {paper['source']} ({paper['measure']}, {paper['test_set']})")
previous = None
for year, err in series.items():
    flag = "  <- worse than the year before" if previous and err > previous else ""
    print(f"{year}: error {err:6.2%}{flag}")
    previous = err
