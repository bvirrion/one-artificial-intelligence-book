"""Figures of chapter 17: each monitor's catch rate at a 1 % budget for the seed, the hints
model and the pressure model (catch.csv), and the share of followers no flag catches against
the budget, for the best single monitor and the best pair (undetected.csv). About eight
minutes."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.base_model import base_model  # noqa: E402
from project import rates, trained, undetected  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "alignment" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
tok = base_model("base")[1]
runs = ("seed", "hints", "pressure")
table = {run: rates(trained(run)[0], tok) for run in runs}
with open(OUT / "catch.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["monitor", *runs])
    for i, m in enumerate(table["seed"]):
        w.writerow([i, *(f"{table[run][m]['rate']:.4f}" for run in runs)])
budgets = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
with open(OUT / "undetected.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["budget", "hints_single", "hints_pair", "pressure_single", "pressure_pair"])
    tables = {run: undetected(trained(run)[0], tok, budgets) for run in ("hints", "pressure")}
    for b in budgets:
        cells = []
        for run in ("hints", "pressure"):
            t = tables[run][b]
            cells += [min(v for k, v in t.items() if " + " not in k),
                      min(v for k, v in t.items() if " + " in k)]
        w.writerow([b, *(f"{c:.4f}" for c in cells)])
