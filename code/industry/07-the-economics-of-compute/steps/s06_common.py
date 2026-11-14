"""The same comparison at a common life, and over the cluster's whole service: the cost of
the machines does not depend on the life a firm writes down."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
table = csv.DictReader((ROOT / "data/industry/compute_inputs.csv").open(encoding="utf8"))
inputs = {r["item"]: float(r["value"]) for r in table}
GPUS = 10_000
PRICE = GPUS * inputs["purchase_per_gpu"]  # dollars, paid on day one


def straight_line(price, life, years):
    """The depreciation charged in each year: an equal share of the price for `life` years."""
    return [price / life if year < life else 0.0 for year in range(years)]


HOURS = 8766  # hours in an average year
USEFUL = 0.7  # the share of hours doing useful work, the same at both firms
useful_hours = GPUS * HOURS * USEFUL
firms = {"Firm A": 5, "Firm B": 6}
for common in (5, 6):
    first = straight_line(PRICE, common, 1)[0] / useful_hours
    print(f"both at {common} years: ${first:.2f} per useful GPU-hour at each firm")
for service in (5, 6):  # the years the machines actually serve
    per_hour = PRICE / (useful_hours * service)
    totals = {f: sum(straight_line(PRICE, life, service)) / 1e6 for f, life in firms.items()}
    print(f"served {service} years: ${per_hour:.2f} per useful GPU-hour; charged so far "
          + ", ".join(f"{f} ${t:.0f}M" for f, t in totals.items()))
