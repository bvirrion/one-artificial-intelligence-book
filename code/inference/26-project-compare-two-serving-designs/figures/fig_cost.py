"""Chart data for chapter 26's cost figure: dollars a million good tokens on sixteen simulated A100s at the
listed price of 2026-11, for each design at three loads a worker. Exact: a simulation."""
import csv
import os
import runpy
from pathlib import Path

from lab.servesim import fleet

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "inference" / HERE.name
os.chdir(HERE)
F = runpy.run_path("steps/s11_sim_scale.py")
Q = F["D"]["Q"]
ROWS = csv.DictReader(open(ROOT / "data/inference/gpus_2026-11.csv", encoding="utf8"))
A100 = float(next(r for r in ROWS if r["name"] == "A100 80GB SXM")["price_gpu_hour"])
KINDS = ("A", "B", "B, bounded")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["x,load,a,b,bounded"]
    for x, per in enumerate((4.0, 8.2, 16.0)):
        trace = F["D"]["T"]["make"](per * 16, F["SECONDS"])
        cost = []
        for kind in KINDS:
            records = fleet(trace, F["Design"](kind), F["GPU"], 16, F["SLOTS"], cache_blocks=F["CACHE"])
            good = sum(len(r.times) for r in records if Q["good"](r))
            cost.append(16 * A100 / (3600 * good / F["SECONDS"]) * 1e6)
        lines.append(f"{x},{len(trace) / F['SECONDS'] / 16:.1f}," + ",".join(f"{c:.3f}" for c in cost))
    (OUT / "cost.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
