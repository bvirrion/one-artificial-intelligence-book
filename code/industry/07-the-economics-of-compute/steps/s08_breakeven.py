"""Owning against renting as utilisation varies: an owned GPU costs every hour, useful or
not; a rented one only the hours it is held. The utilisation at which they cost the same."""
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


RENT = {"on demand": inputs["rent_on_demand"], "256-GPU cluster": inputs["rent_cluster_256"]}
own = {life: tco_per_hour(life)[1] for life in (5, 6)}
heads = "".join(f"{k:>17}" for k in RENT)
print(f"{'utilisation':12}{'own 5 yr':>10}{'own 6 yr':>10}{heads}")
for u in (0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0):
    rents = "".join(f"{p:17.2f}" for p in RENT.values())
    print(f"{u:12.0%}{own[5] / u:10.2f}{own[6] / u:10.2f}{rents}")
for name, price in RENT.items():
    print(f"break-even against {name} (${price}): "
          + ", ".join(f"own {life} yr at {own[life] / price:.0%}" for life in own))
