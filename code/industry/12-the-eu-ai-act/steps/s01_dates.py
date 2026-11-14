"""The AI Act's dates as its Article 113 states them, typed from the text: each provision, the
day it applies from, and how many days that is after the Act entered into force."""
import csv
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def day(s):
    return date.fromisoformat(s) if s else None


rows = load("ai_act_dates.csv")
by_name = {r["provision"]: r for r in rows}
published = day(by_name["publication in the Official Journal"]["applies_enacted"])
in_force = published + timedelta(days=20)          # "the twentieth day following" publication
assert in_force == day(by_name["entry into force"]["applies_enacted"])

print(f"published {published}; in force {in_force} (20 days later)")
for r in sorted(rows, key=lambda r: r["applies_enacted"] or "9"):
    when = day(r["applies_enacted"])
    if when is None or when <= in_force:
        continue
    print(f"{when}  +{(when - in_force).days:4d} days  {r['article']:13} {r['provision']}")
