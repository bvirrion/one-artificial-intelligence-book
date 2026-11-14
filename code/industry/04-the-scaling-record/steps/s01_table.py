"""Eight models whose own reports state their size and data: parameters (and active parameters
for a mixture of experts), training tokens, and the compute or GPU-hours they state."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def num(x):
    return float(x) if x else None


rows = load("models.csv")
for r in rows:
    for k in ("parameters", "active", "tokens", "stated_flop", "gpu_hours"):
        r[k] = num(r[k])


def show(x, unit=""):
    return f"{x:9.3g}{unit}" if x else "       --"


print("model             params   active    tokens  stated FLOP  GPU-hours")
for r in rows:
    print(f"{r['model']:15} {show(r['parameters'])} {show(r['active'])} {show(r['tokens'])}"
          f"    {show(r['stated_flop'])}  {show(r['gpu_hours'])}")
