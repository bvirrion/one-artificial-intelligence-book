"""Required against preferred. Each posting's sections were typed by their headings:
required (minimum, basic, required), preferred (preferred, nice to have, strong candidates
may also), or unmarked (qualifications, you might thrive, you may be a good fit). How do
firms mark them, and where in a research posting does each skill appear?"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
KINDS = ["required", "preferred", "unmarked"]
RESEARCH = ["research scientist", "research engineer"]
SKILLS = ["machine learning", "language models", "reinforcement learning", "python",
          "evaluation", "pytorch"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


fam = load("jobs_families.csv")
print(f"{'firm':10}{'postings':>9}" + "".join(f"{k:>11}" for k in KINDS))
for f in dict.fromkeys(r["firm"] for r in fam):
    rows = [r for r in fam if r["firm"] == f]
    n = sum(int(r["postings"]) for r in rows)
    print(f"{f:10}{n:9}" + "".join(f"{sum(int(r['with_' + k]) for r in rows) / n:11.0%}"
                                   for k in KINDS))
kw = [r for r in load("jobs_keywords.csv") if r["family"] in RESEARCH]
n = sum(int(r["postings"]) for r in fam if r["family"] in RESEARCH)
print(f"\nresearch families, {n} postings: share naming each skill, by kind of section")
print(f"{'skill':24}" + "".join(f"{k:>11}" for k in KINDS) + f"{'any qual.':>11}")
for s in SKILLS:
    got = {w: sum(int(r["postings"]) for r in kw if r["keyword"] == s and r["where"] == w)
           for w in KINDS + ["qualifications"]}
    print(f"{s:24}" + "".join(f"{got[w] / n:11.0%}" for w in KINDS + ["qualifications"]))
