"""Hardware price-performance: peak 32-bit FLOP/s per dollar of launch price, for four
consumer graphics cards, from the maker's datasheets (2 FLOP per core per clock: one FMA)."""
import csv
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/accelerators.csv").open(encoding="utf8")))
t, per_dollar = [], []
for r in rows:
    peak = 2 * int(r["cuda_cores"]) * float(r["boost_ghz"]) * 1e9
    ppd = peak / float(r["launch_price_usd"])
    t.append(date.fromisoformat(r["announced"]).toordinal() / 365.2425)
    per_dollar.append(ppd)
    price = r["launch_price_usd"]
    print(f"{r['announced'][:7]} {r['card']:9} {peak / 1e12:6.1f} TFLOP/s  ${price:>5}"
          f"  {ppd / 1e9:5.1f} GFLOP/s per dollar")
slope = np.polyfit(t, np.log2(per_dollar), 1)[0]
print(f"doubling time {12 / slope:.0f} months (nominal dollars, 4 cards)")
