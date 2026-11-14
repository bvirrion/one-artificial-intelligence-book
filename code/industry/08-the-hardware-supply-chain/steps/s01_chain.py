"""The supply chain of a data-centre accelerator as a table: each stage, its firms, and what
each share measures, typed from dated market reports, filings and a supplier's own page."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("supply.csv")
groups = {}  # one group per stage, basis and period: the unit a share is measured on
for r in rows:
    r["share"] = float(r["share_pct"]) if r["share_pct"] else None
    groups.setdefault((r["stage"], r["basis"], r["period"]), []).append(r)

for (stage, basis, period), g in groups.items():
    firms = ", ".join(r["firm"] + (f" {r['share']:.0f}%" if r["share"] is not None else "")
                      for r in g)
    print(f"{stage:18} {period:7} {basis}\n    {firms}")
