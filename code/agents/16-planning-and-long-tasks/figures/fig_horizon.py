"""Chapter 16's chart: the share of runs done right against the task's length, for the four
strategies of s11_horizon.py and for 0.98 to the n (horizon.csv). Same seeds as the step."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s11_horizon import horizon  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = horizon(ks=(1, 2, 3, 4, 5, 6, 8, 10, 13, 18, 23, 28, 33))
with open(OUT / "horizon.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["steps", "reactive", "plan", "replan", "check", "pn"])
    for n, row in rows.items():
        w.writerow([n, *(f"{v:.3f}" for v in row.values()), f"{0.98 ** n:.3f}"])
