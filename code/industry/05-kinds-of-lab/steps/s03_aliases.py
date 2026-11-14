"""Count one year's notable models by lab: split the rows that name several organisations,
map each name to the lab it is now part of (aliases.csv, dated and ledgered), and credit each
lab once per row."""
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
ALIAS = {a["name"]: a for a in load("aliases.csv")}


def labs(row, level="lab"):
    """The labs a row credits, once each: an alias's lab (or group), or the name itself."""
    return {ALIAS[n][level] if n in ALIAS else n for n in row["organization"].split(";") if n}


counts = Counter(lab for m in year for lab in labs(m))
groups = Counter(g for m in year for g in labs(m, "group"))
print(f"{YEAR}: {len(year)} models")
for name, n in counts.most_common(5):
    print(f"{n:3}  {name}")
print(f"by group: Google {groups['Google']}, Meta {groups['Meta']}, "
      f"OpenAI {groups['OpenAI']}")
