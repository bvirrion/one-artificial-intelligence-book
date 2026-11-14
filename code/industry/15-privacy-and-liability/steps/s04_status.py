"""Where each action stands on a given day: follow the later decisions that change it,
up to that day, and print every status with the date it has been true since."""
import csv
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TODAY = date(2026, 11, 13)            # the day the pages were read
CLASS = {"limitation": "against", "fine": "against", "undertaking": "against",
         "liable": "against", "inquiry": "open", "proceeds": "open", "paused": "measures",
         "measures": "measures", "lifted": "measures", "not liable": "for",
         "dismissed": "for", "opposition upheld": "for"}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("enforcement.csv")
actions = [r for r in rows if not r["changes"]]


def status(r, when=TODAY):
    """The row that holds r's outcome on the day `when`: r itself, or the latest decision in
    the chain of decisions that change it, taken by that day."""
    while True:
        later = [c for c in rows if c["changes"] == r["id"]
                 and date.fromisoformat(c["date"]) <= when]
        if not later:
            return r
        r = min(later, key=lambda c: c["date"])


def table(when=TODAY):
    return {r["id"]: status(r, when) for r in actions
            if date.fromisoformat(r["date"]) <= when}


for when in (date(2025, 1, 1), TODAY):
    now = table(when)
    tally = Counter(CLASS[s["outcome"]] for s in now.values())
    print(f"as of {when}: {len(now)} actions;",
          ", ".join(f"{k} {tally[k]}" for k in ("against", "open", "measures", "for")))
for r in actions:
    s = status(r)
    if s is not r:
        print(f"  {r['id']} {r['party']:8} {r['outcome']:11} -> {s['outcome']:17}",
              f"since {s['date']} ({s['body']})")
