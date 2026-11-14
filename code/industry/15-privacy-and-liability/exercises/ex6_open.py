"""Exercise 6: the matters still open on the day of reading, and how long each has been open."""
from datetime import date

from common import step

s = step("s04_status.py")
ages = []
for r in s["actions"]:
    now = s["status"](r)
    if s["CLASS"][now["outcome"]] == "open" or now["outcome"] == "limitation":
        days = (s["TODAY"] - date.fromisoformat(r["date"])).days
        ages.append(days)
        print(f"{r['id']} {r['body']:15} {r['party'].replace(';', ' + '):30}",
              f"{now['outcome']:10} since {r['date']}  {days:4} days")
ages.sort()
print(f"\n{len(ages)} matters; median age {ages[len(ages) // 2]} days, oldest {ages[-1]} days")
