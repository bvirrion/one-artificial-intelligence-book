"""Two firms buy the same cluster on the same day and run the same work; one depreciates
it over five years, the other over six. Each firm's cost per useful GPU-hour in year one."""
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
cost = {f: straight_line(PRICE, life, 1)[0] / useful_hours for f, life in firms.items()}
for f, life in firms.items():
    print(f"{f}: life {life} years, compute cost ${cost[f]:.2f} per useful GPU-hour")
print(f"Firm B's compute is {1 - cost['Firm B'] / cost['Firm A']:.1%} cheaper")
