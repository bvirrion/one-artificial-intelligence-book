"""The texts after the Act, and the dates as amended by Regulation (EU) 2026/1744, read on
the day this chapter was written: what applies, what moved, and what is still to come."""
import csv
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
AS_OF = date(2026, 11, 13)


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def applies(r):
    return date.fromisoformat(r["applies_amended"] or r["applies_enacted"])


for t in sorted(load("ai_act_texts.csv"), key=lambda t: t["date"]):
    print(f"{t['date']}  {t['text']}: {t['status_2026_11_13']}")
print(f"\nas of {AS_OF}:")
for r in sorted(load("ai_act_dates.csv")[2:], key=applies):
    when = applies(r)
    state = "applies" if when <= AS_OF else f"in {(when - AS_OF).days} days"
    moved = ""
    if r["applies_amended"] and r["applies_enacted"]:
        moved = f" (was {r['applies_enacted']})"
    elif r["applies_amended"]:
        moved = " (new)"
    print(f"  {when}  {state:12} {r['provision']}{moved}")
