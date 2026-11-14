"""Five reproducibility items adapted from the NeurIPS paper checklist (questions 5 to 8),
checked on each project by what its steps and outputs state; then one project in full."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ONE = "17-project-a-reproducible-training-run"


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("record_checklist.csv")
stated, n = Counter(), Counter()
for r in rows:
    stated[r["item"]] += int(r["stated"])
    n[r["item"]] += 1
for item in stated:
    print(f"{item:22} stated in {stated[item]:3} of {n[item]} projects")
full = Counter()
for r in rows:
    full[r["slug"], r["chapter"]] += int(r["stated"])
k = sum(v == len(stated) for v in full.values())
print(f"all five stated: {k} of {len(full)} projects")
print(f"\n{ONE}:")
for r in rows:
    if r["chapter"] == ONE:
        print(f"  {r['item']:22} {'stated' if r['stated'] == '1' else 'not stated'}")
