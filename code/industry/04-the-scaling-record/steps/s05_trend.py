"""Compute over time: a straight line through log2(training compute) by date, on Epoch AI's
481 models from 2010 (CC BY 4.0), and the doubling time with a bootstrap interval."""
import csv
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/epoch_models.csv").open(encoding="utf8")))


def year(d):
    return date.fromisoformat(d).toordinal() / 365.2425


def doubling_months(rows):
    t = np.array([year(r["date"]) for r in rows])
    slope = np.polyfit(t, np.log2([float(r["compute"]) for r in rows]), 1)[0]
    return 12 / slope


def bootstrap(rows, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    picks = (rng.integers(0, len(rows), len(rows)) for _ in range(n))
    return np.percentile([doubling_months([rows[i] for i in p]) for p in picks], [2.5, 97.5])


lo, hi = bootstrap(rows)
print(f"{len(rows)} models, {rows[0]['date']} to {rows[-1]['date']}")
print(f"doubling time {doubling_months(rows):.1f} months (95% bootstrap {lo:.1f}-{hi:.1f})")
