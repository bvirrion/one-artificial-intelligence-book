"""Classify the same postings by their text instead: the team whose words the posting uses
most, title left out (patterns in derive/derive_teams.py). Set the two against each other;
the chapter's team is the title's when it names one, else the text's."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TEAMS = ["pretraining", "post-training", "evaluation", "infrastructure", "safety"]
SHORT = ["pre", "post", "eval", "infra", "safety"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("jobs_teams.csv")
c = Counter()
for r in rows:
    c[r["title_team"], r["text_team"]] += int(r["postings"])
print(f"{'title says / text says':24}" + "".join(f"{s:>8}" for s in SHORT) + f"{'all':>7}")
for a in TEAMS + ["none"]:
    k = [c[a, b] for b in TEAMS]
    print(f"{a:24}" + "".join(f"{x:8}" for x in k) + f"{sum(k):7}")
col = [sum(c[a, b] for a in TEAMS + ["none"]) for b in TEAMS]
print(f"{'all':24}" + "".join(f"{k:8}" for k in col) + f"{sum(col):7}")
named = sum(c[a, b] for a in TEAMS for b in TEAMS)
same = sum(c[a, a] for a in TEAMS)
print(f"\ntitle names a team: the text agrees on {same} of {named} ({same / named:.0%})")
mts = Counter()
for r in rows:
    if r["title_words"] == "member of technical staff":
        mts[r["text_team"]] += int(r["postings"])
print("Member of Technical Staff by text:", ", ".join(f"{s} {mts[t]}" for s, t in
                                                    zip(SHORT, TEAMS, strict=True)))
team = [sum(c[a, b] for b in TEAMS) + c["none", a] for a in TEAMS]
print("the chapter's teams:", ", ".join(f"{s} {k}" for s, k in zip(SHORT, team,
                                                                   strict=True)))
