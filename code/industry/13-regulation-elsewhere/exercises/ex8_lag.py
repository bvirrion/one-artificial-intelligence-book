"""Exercise 8: the first model in Epoch AI's table above each power of ten, and the gaps between
them, against the 10x step that chapter 4's doubling time of 5.7 months predicts."""
import csv
import math
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DOUBLING = 5.7                                    # months, chapter 4
rows = list(csv.DictReader((ROOT / "data/industry/epoch_models.csv").open(encoding="utf8")))
print(f"10x at a doubling every {DOUBLING} months: {math.log2(10) * DOUBLING:.1f} months")
prev = None
for k in range(23, 27):
    first = min((r for r in rows if float(r["compute"]) > 10 ** k), key=lambda r: r["date"])
    d = date.fromisoformat(first["date"])
    gap = f"{(d - prev).days / 30.44:5.1f} months later" if prev else ""
    print(f"> 1e{k}: {d}  {first['model'][:22]:22} {float(first['compute']):.2e}  {gap}".rstrip())
    prev = d
