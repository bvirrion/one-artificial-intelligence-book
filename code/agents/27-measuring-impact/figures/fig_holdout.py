"""The holdout's estimate of the effect, with its 95 % interval, against how many weeks it has
run, from s04_holdout.py's desk: holdout.csv (weeks, estimate, low, high, relative)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/agents" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from desk import LAUNCH, WEEKS, desk  # noqa: E402
from lab.evalstats import unpaired_diff  # noqa: E402

tickets, joined, held = desk()
known = joined < LAUNCH
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "holdout.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["weeks", "estimate", "low", "high"])
    for weeks in range(1, WEEKS - LAUNCH + 1):
        rate = tickets[known, LAUNCH:LAUNCH + weeks].sum(1) / weeks
        holdout = rate[held[known]]
        iv = unpaired_diff(rate[~held[known]], holdout).interval
        w.writerow([weeks] + [f"{x / holdout.mean():.4f}" for x in (iv.estimate, iv.low,
                                                                       iv.high)])
