"""The actions this chapter reads, one row per decision as typed from the regulators'
and the courts' own pages: who acted, against whom, with what outcome, and which
earlier row it changes."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("enforcement.csv")
for r in sorted(rows, key=lambda r: r["date"]):
    party = r["party"].replace(";", " + ")
    change = f"changes {r['changes']}" if r["changes"] else ""
    line = f"{r['date']} {r['id']} {r['body']:17} {party:29} {r['outcome']:17} {change}"
    print(line.rstrip())
actions = [r for r in rows if not r["changes"]]
parties = sorted({p for r in actions for p in r["party"].split(";")})
print(f"\n{len(rows)} rows: {len(actions)} actions,",
      f"{len(rows) - len(actions)} later decisions that change one; {len(parties)} parties")
print("parties:", ", ".join(parties))
