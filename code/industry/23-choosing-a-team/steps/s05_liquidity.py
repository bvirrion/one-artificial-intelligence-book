"""B's shares become money only at a liquidity event, a tender offer or a listing.
Assumptions, ours: an event comes with a chance of 15 % a year; the grant is valued at
the first event's price; with no event within seven years of the grant the shares are
forfeited, as one private lab's filed RSU terms provide. Same price model as s04, seed
23; nothing is discounted."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SEED, PATHS, YEARS, HAZARD, VOL = 23, 10_000, 7, 0.15, 0.60


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rng = np.random.default_rng(SEED)
b = {r["offer"]: r for r in load("offers.csv")}["B private"]
s = VOL / np.sqrt(12)
price = np.exp(np.cumsum(rng.normal(-s * s / 2, s, size=(PATHS, 12 * YEARS)), axis=1))
monthly = 1 - (1 - HAZARD) ** (1 / 12)
event = rng.geometric(monthly, size=PATHS)               # month of the first event
sold = event <= 12 * YEARS
at = price[np.arange(PATHS), np.minimum(event, 12 * YEARS) - 1]
equity = np.where(sold, int(b["grant"]) * at, 0)
total = 4 * int(b["salary"]) + equity
print(f"event within 4 years {np.mean(event <= 48):.0%}, within 7 years {sold.mean():.0%}; "
      f"forfeited {1 - sold.mean():.0%}")
q10, q50, q90 = np.percentile(total, [10, 50, 90]) / 1000
mean = total.mean() / 1000
print(f"B private  mean {mean:6.0f}k  P10 {q10:6.0f}k  P50 {q50:6.0f}k  P90 {q90:6.0f}k")
print(f"equity worth nothing on {np.mean(equity == 0):.0%} of paths")
