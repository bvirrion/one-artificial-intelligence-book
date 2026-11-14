"""Exercise 3: the stated rate of hours per page at 1.5, 2 and 3: the hours of the 240-hour plan's
six projects, and the weeks they take at 10 hours a week."""
from common import step

s8 = step("s08_plan.py")
for rate in (1.5, 2.0, 3.0):
    hours = sum(int(p["pages"]) * rate for p in s8["plan"])
    print(f"{rate} h a page: {hours:4.0f} hours, {hours / 10:4.0f} weeks at 10 hours a week")
