"""Exercise 1: for each action that a later decision changed, how long the first outcome stood."""
from datetime import date

from common import step

s = step("s04_status.py")
for r in s["actions"]:
    later = s["status"](r)
    if later is not r:
        days = (date.fromisoformat(later["date"]) - date.fromisoformat(r["date"])).days
        print(f"{r['id']} {r['party']:7} {r['outcome']:11} {r['date']} -> {later['outcome']:17}",
              f"{later['date']}  stood {days:4} days")
