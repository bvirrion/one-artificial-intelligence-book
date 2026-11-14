"""Compute over time: a straight line through log2(training compute) by date, on Epoch AI's
models from 2010, refitted on the subsets a press list, a reader or a sceptic would pick."""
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


def top_per_year(rows, k=3):
    by = {}
    for r in rows:
        by.setdefault(r["date"][:4], []).append(r)
    return [r for g in by.values() for r in sorted(g, key=lambda r: -float(r["compute"]))[:k]]


subsets = {
    "all models": rows,
    "Epoch's frontier models": [r for r in rows if r["frontier"] == "yes"],
    "language models": [r for r in rows if "Language" in r["domain"]],
    "confident estimates": [r for r in rows if r["confidence"] == "Confident"],
    "3 largest each year": top_per_year(rows),
    "all models from 2018": [r for r in rows if r["date"] >= "2018"],
}
for name, sub in subsets.items():
    print(f"{name:24} {len(sub):4} models: doubles every {doubling_months(sub):5.1f} months")
