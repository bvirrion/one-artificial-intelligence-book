"""The total cost of owning one GPU for an hour: capital at a cost of capital, power through
the facility's PUE, space and operations. Stated inputs come from the ledger; invented ones
are marked."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
path = ROOT / "data/industry/compute_inputs.csv"
table = list(csv.DictReader(path.open(encoding="utf8")))
inputs = {r["item"]: float(r["value"]) for r in table}
HOURS = 8766  # hours in an average year


def annuity(price, life, rate):
    """The equal yearly payment that repays `price` with interest over `life` years."""
    return price * rate / (1 - (1 + rate) ** -life)


def tco_per_hour(life, x=inputs):
    kw = x["system_max_power"] / x["gpus_per_system"]  # its share of the system, at most
    parts = {
        "capital": annuity(x["purchase_per_gpu"], life, x["cost_of_capital"]) / HOURS,
        "power": kw * x["pue"] * x["electricity_price"],
        "space": kw * x["facility_per_kw_month"] * 12 / HOURS,
        "operations": x["operations_per_gpu_hour"],
    }
    return parts, sum(parts.values())


for r in table:
    print(f"  {r['item']:24}{r['value']:>8} {r['unit']:18}{r['kind']}")
for life in (5, 6):
    parts, total = tco_per_hour(life)
    terms = " + ".join(f"{k} {v:.3f}" for k, v in parts.items())
    print(f"own {life} yr: {terms} = ${total:.2f} a GPU-hour")
