"""Who the postings are open to: the level a title names, and the fewest years of experience
the qualifications ask for, by team."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TEAMS = ["pretraining", "post-training", "evaluation", "infrastructure", "safety"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def table(name, col, label):
    rows = load(name)
    keys = list(dict.fromkeys(r[col] for r in rows))
    n = {(r["team"], r[col]): int(r["postings"]) for r in rows}
    print(f"{label:16}" + "".join(f"{k:>13}" for k in keys))
    for t in TEAMS:
        print(f"{t:16}" + "".join(f"{n[t, k]:13}" for k in keys))
    tot = {k: sum(n[t, k] for t in TEAMS) for k in keys}
    print(f"{'all':16}" + "".join(f"{tot[k]:13}" for k in keys))
    return tot


lev = table("jobs_levels.csv", "level", "level in title")
print()
yrs = table("jobs_years.csv", "years_asked", "years asked")
k = sum(yrs.values())
stated = k - yrs["not stated"]
print(f"\nno level in the title: {lev['not named']} of {k}; years stated: {stated} of {k},",
      f"of which 5 or more: {yrs['5-7'] + yrs['8+']}")
