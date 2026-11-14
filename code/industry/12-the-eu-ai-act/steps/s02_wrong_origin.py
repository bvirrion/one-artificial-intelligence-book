"""The same dates rebuilt from offsets, as summaries state them ("in 12 months"), counted from
the date of publication: the table a hurried reader builds, against the article's dates."""
import csv
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/ai_act_dates.csv").open(encoding="utf8")))
stated = {r["provision"]: date.fromisoformat(r["applies_enacted"])
          for r in rows if r["applies_enacted"]}
OFFSETS = {"general provisions; prohibited practices": 6,
           "GPAI models; governance; penalties": 12,
           "general application; transparency; GPAI fines": 24,
           "high-risk: Art. 6(1) and Annex I": 36}


def add_months(d, months):
    y, m = divmod(d.month - 1 + months, 12)
    return d.replace(year=d.year + y, month=m + 1)


origin = stated["publication in the Official Journal"]
print(f"counted from publication, {origin}:")
for name, months in OFFSETS.items():
    built = add_months(origin, months)
    gap = (built - stated[name]).days
    print(f"  {months:2d} months  {built}  stated {stated[name]}  {gap:+d} days")
