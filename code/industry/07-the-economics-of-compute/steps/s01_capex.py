"""Four firms' capital expenditure as their cash-flow statements file it, by fiscal year:
purchases of (or additions to) property and equipment, in billions of dollars."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("capex.csv")
for r in rows:
    r["capex"], r["revenue"] = int(r["capex_musd"]) / 1e3, int(r["revenue_musd"]) / 1e3
FIRMS = list(dict.fromkeys(r["firm"] for r in rows))
YEARS = sorted({r["fiscal_year"] for r in rows})
cell = {(r["firm"], r["fiscal_year"]): r for r in rows}

print(f"{'capex, $B':12}" + "".join(f"{y:>9}" for y in YEARS) + "  year ends")
for f in FIRMS:
    ends = cell[f, YEARS[-1]]["year_end"][5:]
    print(f"{f:12}" + "".join(f"{cell[f, y]['capex']:9.1f}" for y in YEARS) + f"  {ends}")
print(f"{'four firms':12}" + "".join(f"{sum(cell[f, y]['capex'] for f in FIRMS):9.1f}"
                                     for y in YEARS))
