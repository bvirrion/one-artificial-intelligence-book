"""How long from an idea's paper to the things built on it: the months between each row and
the row it builds on, from releases.csv (a date known to the month counts as the 1st)."""
import csv
import re
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LEDGER = ROOT / "sources/industry/03-the-transformer-era.md"


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def ledger_ids(path):
    return set(re.findall(r"^\| (F\d+) \|", path.read_text(encoding="utf8"), re.M))


rows = load("releases.csv")
missing = [r["item"] for r in rows if r["ledger"] not in ledger_ids(LEDGER)]
assert not missing, f"rows citing no ledger row: {missing}"
by_item = {r["item"]: r for r in rows}


def months(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days / 30.44


gaps = Counter()
for r in rows:
    if r["builds_on"]:
        base = by_item[r["builds_on"]]
        gap = months(base["date"], r["date"])
        gaps[r["builds_on"]] += 1
        print(f"{r['item'][:26]:26} {gap:5.1f} months after {base['item']}"
              + (" (month only)" if r["precision"] == "month" else ""))
