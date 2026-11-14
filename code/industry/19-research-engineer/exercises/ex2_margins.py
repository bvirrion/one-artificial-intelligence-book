"""Exercise 2: how far ahead is the winning team's count in the text classifier? Ties go to the
first team in the list (pretraining, post-training, evaluation, infrastructure, safety)."""
import csv
from collections import Counter

from common import step

s = step("s02_text.py")
rows = list(csv.DictReader((s["ROOT"] / "data/industry/jobs_team_margins.csv").open(encoding="utf8")))
by = Counter()
print(f"{'text team':16}" + "".join(f"{m:>6}" for m in ("0", "1", "2", "3-4", "5+")))
for t in s["TEAMS"]:
    got = {r["margin"]: int(r["postings"]) for r in rows if r["team"] == t}
    by.update(got)
    print(f"{t:16}" + "".join(f"{got[m]:6}" for m in ("0", "1", "2", "3-4", "5+")))
n = sum(by.values())
print(f"ties: {by['0']} of {n} ({by['0'] / n:.0%}); margin of one or less: {by['0'] + by['1']}",
      f"({(by['0'] + by['1']) / n:.0%})")
