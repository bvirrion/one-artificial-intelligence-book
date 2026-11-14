"""Each firm's capital expenditure against the year before, and as a share of its revenue."""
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

print(f"{'':12}" + "".join(f"{'growth ' + y:>13}" for y in YEARS[1:])
      + "".join(f"{'of revenue ' + y:>17}" for y in YEARS))
for f in FIRMS:
    growth = [cell[f, y]["capex"] / cell[f, p]["capex"] - 1
              for p, y in zip(YEARS, YEARS[1:], strict=False)]
    share = [cell[f, y]["capex"] / cell[f, y]["revenue"] for y in YEARS]
    row = "".join(f"{g:13.0%}" for g in growth) + "".join(f"{s:17.1%}" for s in share)
    print(f"{f:12}{row}")
