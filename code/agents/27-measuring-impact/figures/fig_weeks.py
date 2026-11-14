"""Tickets a week over the desk's two years, from s01_desk.py's desk: weeks.csv (week,
tickets, and the tickets of the held-out customers scaled to the whole desk)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/agents" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from desk import HOLDOUT, WEEKS, desk  # noqa: E402

tickets, joined, held = desk()
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "weeks.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["week", "tickets", "holdout"])
    for week in range(WEEKS):
        scaled = tickets[held, week].sum() / HOLDOUT
        w.writerow([week, tickets[:, week].sum(), f"{scaled:.1f}"])
