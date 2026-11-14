"""The transformer era as a table: papers, releases and products from 2013 to 2025, typed from
each organisation's own paper or page. Every row must cite a row of the chapter's ledger."""
import csv
import re
from collections import Counter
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
print(f"{len(rows)} rows, {rows[0]['date']} to {rows[-1]['date']}, none uncited")
by_year = Counter(r["date"][:4] for r in rows)
print("by year:", " ".join(f"{y}:{n}" for y, n in sorted(by_year.items())))
print("by kind:", dict(Counter(r["kind"] for r in rows).most_common()))
orgs = {r["organisation"] for r in rows}
print(f"{len(orgs)} organisations; the rows are our choice, not a census")
