"""Stage 1, continued: hours per project from its planned pages at a stated rate, with a
range. The rate is our assumption: reading, typing and running a project page takes two
hours, between one and a half and three."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RATE, LOW, HIGH = 2.0, 1.5, 3.0                       # hours per planned page


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def hours(p, rate=RATE):
    return int(p["pages"]) * rate


projects = load("series_projects.csv")
sizes = sorted({int(p["pages"]) for p in projects})
print(f"planned pages per project: {sizes}")
one = projects[0]
print(f"one project: {hours(one, LOW):.0f} to {hours(one, HIGH):.0f} hours, "
      f"{hours(one):.0f} at the stated rate")
total = sum(hours(p) for p in projects)
years = total / 10 / 52
print(f"all {len(projects)} projects: {total:,.0f} hours; at 10 a week, {years:.1f} years")
