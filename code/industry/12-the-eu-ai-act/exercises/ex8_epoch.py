"""Exercise 8: in chapter 4's derived Epoch AI table (CC BY 4.0), how many models of each year
estimate their compute above 10^23 and above 10^25 FLOP?"""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/epoch_models.csv").open(encoding="utf8")))
above23, above25, total = Counter(), Counter(), Counter()
for r in rows:
    y, c = int(r["date"][:4]), float(r["compute"])
    total[y] += 1
    above23[y] += c > 1e23
    above25[y] += c > 1e25
print("year  models  >1e23  >1e25")
for y in sorted(total):
    if y >= 2018:
        print(f"{y}  {total[y]:6d}  {above23[y]:5d}  {above25[y]:5d}")
print(f"all   {sum(total.values()):6d}  {sum(above23.values()):5d}  {sum(above25.values()):5d}")
