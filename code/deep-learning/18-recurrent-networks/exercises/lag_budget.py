"""Weekend problem: the lag at which s05's gradient falls below a floor, against ln(floor) / ln(rho)."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "figdata/deep-learning/18-recurrent-networks/radius.csv").open()))
for name, rho in (("rho05", 0.5), ("rho10", 1.0)):
    top = float(rows[0][name])
    for floor in (1e-3, 1e-6):
        measured = next((int(r["lag"]) for r in rows if float(r[name]) < floor * top), None)
        budget = math.log(floor) / math.log(rho) if rho < 1 else math.inf
        print(f"rho {rho}: floor {floor:.0e}: measured lag {measured}, budget ln(floor)/ln(rho) = {budget:.1f}")
for rho in (0.9, 0.99, 0.999):
    print(f"rho {rho}: lag budget at a floor of 1e-6: {math.log(1e-6) / math.log(rho):.0f} steps")
for hidden, window in ((128, 64), (1024, 1000)):
    floats = 32 * window * hidden * 6  # batch 32; six vectors per step: four gates, the cell, its tanh
    print(f"hidden {hidden}, window {window}: about {floats * 4 / 2**20:.0f} MiB of activations per layer")
