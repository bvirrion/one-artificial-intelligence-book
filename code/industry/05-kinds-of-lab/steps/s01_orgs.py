"""Seven organisations that build models, each with the kind we assign it and the structure
its own pages state, as of the date of the page; and Epoch AI's table of notable models."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


orgs = load("orgs.csv")
models = load("epoch_orgs.csv")
for o in orgs:
    founded = o["founded"] or "--"
    print(f"{o['organisation']:15} {o['kind']:19} {founded:5} {o['as_of']}  {o['structure']}")
print(f"Epoch AI: {len(models)} notable models, {models[0]['date']} to {models[-1]['date']}")
