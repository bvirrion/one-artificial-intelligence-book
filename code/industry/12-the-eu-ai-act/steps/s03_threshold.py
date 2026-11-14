"""Chapter 4's models against the Act's presumption of high-impact capabilities, 10^25 FLOP,
and the guidelines' indicative criterion for a general-purpose model, 10^23 FLOP: stated
compute only."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PRESUMPTION = 1e25            # Article 51(2): "greater than 10^25"
INDICATIVE = 1e23             # guidelines, paragraph 17

rows = list(csv.DictReader((ROOT / "data/industry/models.csv").open(encoding="utf8")))
print("model            stated FLOP  x 10^25   orders below  above 10^23")
for r in rows:
    if not r["stated_flop"]:
        print(f"{r['model']:16} {'no compute stated':>11}")
        continue
    c = float(r["stated_flop"])
    below = math.log10(PRESUMPTION / c)
    print(f"{r['model']:16} {c:11.2e}  {c / PRESUMPTION:7.3f}  {below:12.2f}"
          f"  {'yes' if c > INDICATIVE else 'no':>11}")
