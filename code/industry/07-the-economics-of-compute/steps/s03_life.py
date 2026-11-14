"""The changes of servers' useful life that five firms state in their annual reports, in the
order they took effect, with the effect each firm stated for the first year."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/useful_life.csv").open(encoding="utf8")))

for r in sorted(rows, key=lambda r: r["effective"]):
    change = f"{r['from_years'] or '?':>3} -> {r['to_years']:>3} years"
    print(f"{r['effective']}  {r['firm']:10} {change}  {r['stated_effect'] or '--'}")
    print(f"{'':12}{r['assets']}")
stated = [r for r in rows if r["from_years"]]
longer = sum(float(r["to_years"]) > float(r["from_years"])
             for r in stated)
print(f"{len(rows)} changes; of the {len(stated)} that state the old life, "
      f"{longer} lengthen it and {len(stated) - longer} shortens it")
