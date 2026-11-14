"""Data-centre electricity as two agencies estimate and project it, with the growth a
year that each projection implies."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/power.csv").open(encoding="utf8")))
twh = {}
for r in rows:
    value = r["value"] or f"{r['low']}-{r['high']}"
    print(f"{r['source']:5} {r['scope']:31} {r['year']}  {value:>9} {r['unit']:3}  "
          f"{r['kind']}")
    if r["unit"] == "TWh":
        twh[r["source"], r["year"]] = [float(r[k]) for k in ("value", "low", "high") if r[k]]


def growth(start, end, years):
    return (end / start) ** (1 / years) - 1


world = growth(twh["IEA", "2024"][0], twh["IEA", "2030"][0], 6)
print(f"IEA world 2024-2030: {world:.1%} a year")
past = growth(twh["LBNL", "2014"][0], twh["LBNL", "2023"][0], 9)
low, high = (growth(twh["LBNL", "2023"][0], v, 5) for v in twh["LBNL", "2028"])
print(f"LBNL US 2014-2023: {past:.1%} a year; 2023-2028: {low:.1%} to {high:.1%} a year")
