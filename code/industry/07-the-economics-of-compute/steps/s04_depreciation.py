"""The yearly cost of one cluster under straight-line depreciation, at three useful lives.
The cluster is invented: 10,000 GPUs at an installed price of $45,000 each."""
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


print(f"cluster: {GPUS:,} GPUs, ${PRICE / 1e6:.0f}M; yearly depreciation, $M")
heads = "".join(f"{'year ' + str(y + 1):>9}" for y in range(6))
print(f"{'life':6}{heads}{'total':>9}")
for life in (4, 5, 6):
    charges = straight_line(PRICE, life, 6)
    row = "".join(f"{c / 1e6:9.1f}" for c in charges)
    print(f"{life:2} yr {row}{sum(charges) / 1e6:9.0f}")
