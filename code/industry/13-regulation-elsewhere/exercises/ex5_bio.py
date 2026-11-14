"""Exercise 5: EO 14110's biology clause covered models 'using primarily biological sequence
data' above 10^23. Epoch AI's domain tags against two readings of 'primarily'."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/epoch_models.csv").open(encoding="utf8")))
above = [r for r in rows if float(r["compute"]) > 1e23]
tagged = [r for r in above if "Biology" in r["domain"].split(";")]
only = [r for r in tagged if r["domain"] == "Biology"]
print(f"above 10^23: {len(above)}; tagged Biology: {len(tagged)}; tagged Biology only: {len(only)}")
for r in tagged:
    print(f"  {r['date']}  {r['model']:24} {float(r['compute']):.2e}  {r['domain']}")
biology = [r for r in rows if r["domain"] == "Biology"]
top = max(biology, key=lambda r: float(r["compute"]))
print(f"Biology-only models in the table: {len(biology)}; largest {top['model']}"
      f" at {float(top['compute']):.2e}, {1e26 / float(top['compute']):.0f}x below 10^26")
