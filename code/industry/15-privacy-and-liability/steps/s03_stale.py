"""Where each action stands, from the outcome column: the obvious status table,
written without asking when each outcome was read."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CLASS = {"limitation": "against", "fine": "against", "undertaking": "against",
         "liable": "against", "inquiry": "open", "proceeds": "open", "paused": "measures",
         "not liable": "for"}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


actions = [r for r in load("enforcement.csv") if not r["changes"]]
for r in actions:
    print(f"{r['id']} {r['party'].replace(';', ' + '):30} status: {r['outcome']}")
tally = Counter(CLASS[r["outcome"]] for r in actions)
sides = ("against", "open", "measures", "for")
print("\nstatus:", ", ".join(f"{k} {tally[k]}" for k in sides))
print("standing orders or fines:", ", ".join(f"{r['id']} {r['party']}" for r in actions
                                            if r["outcome"] in ("limitation", "fine")))
