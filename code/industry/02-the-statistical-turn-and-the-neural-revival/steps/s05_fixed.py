"""One measure per series: top-5 error on the provided data, then with outside data allowed.
The halving time of the error is fitted as a straight line through log2(error) by year."""
import csv
from pathlib import Path

import numpy as np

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


def halving_time(series):
    years, errs = np.array(list(series)), np.array(list(series.values()))
    slope = np.polyfit(years, np.log2(errs), 1)[0]  # doublings per year, negative
    return -1 / slope


for outside in (False, True):
    s = winners(rows, outside)
    label = "with outside data" if outside else "provided data only"
    print(f"{label:18}: {s[2010]:.2%} in 2010, {s[2017]:.2%} in 2017, "
          f"x{s[2010] / s[2017]:.1f}; halves every {halving_time(s):.2f} years")
