"""The 6PD rule applied to every row with parameters and tokens, as a table-filler would apply
it: parameters means the parameter count each report gives first."""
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


est = {r["model"]: six_pd(r["parameters"], r["tokens"]) for r in rows if r["tokens"]}
for model, flop in sorted(est.items(), key=lambda kv: -kv[1]):
    print(f"{model:15} {flop:.3g} FLOP   x{flop / est['Llama 3.1 405B']:.2f} of Llama 405B")
