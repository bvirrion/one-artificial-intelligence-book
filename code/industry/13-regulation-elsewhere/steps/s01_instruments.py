"""The texts this chapter reads, typed from each one: jurisdiction, kind, the day it was adopted,
the day it took or takes effect, the day it ended, and its status on the day of reading."""
import csv
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
AS_OF = date(2026, 11, 13)


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def day(s):
    return date.fromisoformat(s) if s else None


def status(r, when=AS_OF):
    """The state of a text on a day: ended, not law yet, not binding, in effect, or due."""
    if day(r["ended"]) and day(r["ended"]) <= when:
        return "ended", r["ended"]
    if r["kind"] in ("bill", "convention") and not r["effective"]:
        return "not law", ""
    if r["binding"] == "no":
        return "not binding", ""
    start = day(r["effective"])
    return ("in effect", "") if start <= when else ("due", r["effective"])


rows = load("instruments.csv")
counts = {}
for r in rows:
    state, when = status(r)
    counts[state] = counts.get(state, 0) + 1
    print(f"{r['jurisdiction']:14} {r['instrument']:37} {r['adopted']}  {state} {when}".rstrip())
print(f"\n{len(rows)} texts on {AS_OF}:", "; ".join(f"{k} {v}" for k, v in counts.items()))
