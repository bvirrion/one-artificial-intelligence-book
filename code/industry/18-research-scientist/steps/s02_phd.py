"""How many research-scientist postings require a doctorate? A first count: a posting
requires one when any line of it matches a pattern for 'PhD'."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


fam = [r for r in load("jobs_families.csv") if r["family"] == "research scientist"]
phd = [r for r in load("jobs_phd.csv") if r["family"] == "research scientist"
       and r["category"] == "names a doctorate"]
print(f"{'firm':10}{'postings':>10}{'require a PhD':>15}{'share':>8}")
for f in fam:
    n = int(f["postings"])
    k = sum(int(r["postings"]) for r in phd if r["firm"] == f["firm"])
    print(f"{f['firm']:10}{n:10}{k:15}{k / n:8.0%}")
n = sum(int(f["postings"]) for f in fam)
k = sum(int(r["postings"]) for r in phd)
print(f"\nresearch scientists: {k} of {n} postings require a doctorate ({k / n:.0%})")
