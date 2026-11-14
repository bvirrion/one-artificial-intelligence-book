"""Exercise 8: the forward-deployed duty sentences, firm by firm: how many each firm's postings
carry, how many name no activity, and how many name travel or being on site."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
c = Counter()
for r in csv.DictReader((ROOT / "data/industry/jobs_fde_duties.csv").open(encoding="utf8")):
    k = int(r["sentences"])
    c[r["firm"], "all"] += k
    c[r["firm"], "none"] += k * (r["activities"] == "none")
    c[r["firm"], "travel"] += k * ("travel" in r["activities"])
    c[r["firm"], "several"] += k * (r["activities"].count(";") > 0)
for f in dict.fromkeys(f for f, _ in c):
    a = c[f, "all"]
    print(f"{f:10} {a:4} duty sentences; no activity {c[f, 'none'] / a:4.0%}; travel or on site "
          f"{c[f, 'travel']:3}; more than one activity {c[f, 'several'] / a:4.0%}")
