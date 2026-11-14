"""Count one year's notable models by organisation, joining on the name exactly as the table
writes it."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


orgs = load("orgs.csv")
models = load("epoch_orgs.csv")
YEAR = "2023"
year = [m for m in models if m["date"].startswith(YEAR)]
counts = Counter(m["organization"] for m in year)
print(f"{YEAR}: {len(year)} models, {len(counts)} distinct organisation fields")
for name, n in counts.most_common(7):
    print(f"{n:3}  {name}")
