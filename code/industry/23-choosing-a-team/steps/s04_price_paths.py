"""Four years' value under generated share-price paths: salary plus the vested shares at
the price of month 48. Assumptions, ours: monthly log returns with no expected gain, a
volatility of 30 % a year for the public firm and 60 % for the private one; 10,000 paths
from seed 23."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SEED, PATHS, MONTHS = 23, 10_000, 48
VOL = {"A public": 0.30, "B private": 0.60}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def price_paths(vol, rng):
    s = vol / np.sqrt(12)
    steps = rng.normal(-s * s / 2, s, size=(PATHS, MONTHS))  # mean of exp(step) is 1
    return np.exp(np.cumsum(steps, axis=1))                  # price over grant price


rng = np.random.default_rng(SEED)
offers = {r["offer"]: r for r in load("offers.csv")}
total = {}
for name, o in offers.items():
    p = price_paths(VOL[name], rng)
    total[name] = 4 * int(o["salary"]) + int(o["grant"]) * p[:, -1]
    q10, q50, q90 = np.percentile(total[name], [10, 50, 90]) / 1000
    mean = total[name].mean() / 1000
    print(f"{name:10} mean {mean:6.0f}k  P10 {q10:6.0f}k  P50 {q50:6.0f}k  P90 {q90:6.0f}k")
a, b = total.values()
print(f"B below A on {np.mean(b < a):.0%} of paths; seed {SEED}, {PATHS:,} paths")
