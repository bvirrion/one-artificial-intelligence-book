"""What a firm's own labels say about its research postings: the family chapter 17's rule
gives the title, the team the title names after its comma, and the board's department."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TEAMS = ["pretraining", "post-training", "evaluation", "infrastructure", "safety", "none"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("jobs_teams.csv")
fam, title = Counter(), Counter()
for r in rows:
    fam[r["firm"], r["family"]] += int(r["postings"])
    title[r["title_team"]] += int(r["postings"])
print(f"{sum(title.values())} research postings; by title family:")
for f in dict.fromkeys(r["firm"] for r in rows):
    sci, eng = fam[f, "research scientist"], fam[f, "research engineer"]
    print(f"  {f:10} scientist {sci:3}   engineer {eng:3}")
mts = [r for r in rows if r["title_words"] == "member of technical staff"]
k = sum(int(r["postings"]) for r in mts)
firms, fams = sorted({r["firm"] for r in mts}), sorted({r["family"] for r in mts})
print(f"\n'Member of Technical Staff': {k} titles;", "firms", firms, "families", fams)
deps = [d for d in load("jobs_departments.csv") if d["firm"] == "Cohere"]
print("Cohere's departments:", ", ".join(f"{d['department']} {d['postings']}"
                                         for d in deps))
print("\nteam named in the title:")
print("  " + ", ".join(f"{t} {title[t]}" for t in TEAMS))
