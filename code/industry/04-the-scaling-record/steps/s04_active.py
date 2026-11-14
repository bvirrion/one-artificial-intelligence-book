"""The 6PD rule with the parameters that each token actually uses: active parameters for a
mixture of experts, all of them for a dense model. DeepSeek-V3 against Epoch's estimate."""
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


ds = next(r for r in rows if r["model"] == "DeepSeek-V3")
total, active = six_pd(ds["parameters"], ds["tokens"]), six_pd(ds["active"], ds["tokens"])
epoch_rows = load("epoch_models.csv")
epoch = next(float(r["compute"]) for r in epoch_rows if r["model"] == "DeepSeek-V3")
print(f"DeepSeek-V3 total params : {total:.3g} FLOP")
print(f"DeepSeek-V3 active params: {active:.3g} FLOP   (total/active = {total / active:.1f})")
print(f"Epoch's estimate         : {epoch:.3g} FLOP")
print(f"stated cost: {ds['gpu_hours']:,.0f} GPU-hours x ${ds['price_per_hour']}/h = "
      f"${ds['gpu_hours'] * float(ds['price_per_hour']) / 1e6:.3f}M")
