"""The record by year: actions taken, decisions that changed one, and where all of
them stood at each year's end; then the questions as they stand on the day of reading."""
import contextlib
import io
import runpy
from collections import Counter
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):      # reuse status() and table(), quietly
    s = runpy.run_path(str(HERE / "s04_status.py"), run_name="lib")
rows, actions, CLASS = s["rows"], s["actions"], s["CLASS"]
SIDES = ["against", "open", "measures", "for"]
print("year  actions changes  at year end: " + " ".join(f"{k:>8}" for k in SIDES))
for year in range(2023, 2027):
    end = min(date(year, 12, 31), s["TODAY"])
    took = sum(r["date"][:4] == str(year) for r in actions)
    changed = sum(r["date"][:4] == str(year) for r in rows if r["changes"])
    tally = Counter(CLASS[x["outcome"]] for x in s["table"](end).values())
    print(f"{year} {took:8} {changed:7}  {'':13}"
          + " ".join(f"{tally[k]:8}" for k in SIDES))
print(f"\n{'question':13}" + " ".join(f"{k:>8}" for k in SIDES))
for q in ["lawful_basis", "transparency", "accuracy", "minors", "security", "assessment",
          "liability"]:
    tally = Counter(CLASS[s["status"](r)["outcome"]] for r in actions
                    if q in r["questions"].split(";"))
    print(f"{q:13}" + " ".join(f"{tally[k]:8}" for k in SIDES))
