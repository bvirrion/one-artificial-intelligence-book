"""Which families ask for reinforcement learning and for machine learning? A first count:
a posting names a skill when its lower-cased text contains the skill's short form."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FAMILIES = ["research scientist", "research engineer", "infrastructure and systems",
            "software engineering", "applied AI and data science", "human data",
            "business and operations", "other"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


fam = load("jobs_families.csv")
sub = [r for r in load("jobs_substring.csv") if r["rule"] == "substring"]
print(f"{'family':28}{'postings':>9}{'name rl':>9}{'share':>7}{'name ml':>9}{'share':>7}")
for x in FAMILIES:
    n = sum(int(r["postings"]) for r in fam if r["family"] == x)
    rl = sum(int(r["postings"]) for r in sub if r["family"] == x and r["token"] == "rl")
    ml = sum(int(r["postings"]) for r in sub if r["family"] == x and r["token"] == "ml")
    print(f"{x:28}{n:9}{rl:9}{rl / n:7.0%}{ml:9}{ml / n:7.0%}")
n = sum(int(r["postings"]) for r in fam)
rl = sum(int(r["postings"]) for r in sub if r["token"] == "rl")
print(f"\nall families: {rl} of {n} postings name reinforcement learning ({rl / n:.0%})")
