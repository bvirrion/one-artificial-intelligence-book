"""Two offers as data: salary, an equity grant valued at the grant price, the years it
vests over, the cliff, how often it vests after the cliff, and whether the shares can be
sold. Invented."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


offers = {r["offer"]: r for r in load("offers.csv")}
fields = ["salary", "grant", "years", "cliff_months", "every_months", "shares_sellable"]
print(f"{'':16}" + "".join(f"{o:>14}" for o in offers))
for f in fields:
    vals = [offers[o][f] for o in offers]
    vals = [f"{int(v):,}" if v.isdigit() else v for v in vals]
    print(f"{f:16}" + "".join(f"{v:>14}" for v in vals))
