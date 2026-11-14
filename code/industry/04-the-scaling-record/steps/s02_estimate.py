"""The 6PD rule against what the reports state: training compute is about six times the
parameters times the tokens, for the rows that state parameters, tokens and compute."""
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


def six_pd(params, tokens):
    """Training FLOP: about 2 per parameter per token forward and 4 backward."""
    return 6 * params * tokens


for r in rows:
    if r["parameters"] and r["tokens"] and r["stated_flop"]:
        est = six_pd(r["parameters"], r["tokens"])
        print(f"{r['model']:15} 6PD {est:.3g}  stated {r['stated_flop']:.3g}  "
              f"ratio {est / r['stated_flop']:.2f}")
