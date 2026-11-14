"""Exercise 6: the same project at Mercor's stated average contracted rate for experts."""
from common import step

s = step("s04_labels.py")
for hourly in (20.0, 60.0, 90.0):
    hours, total = s["cost"](s["ITEMS"], s["RATERS"], hourly)
    print(f"${hourly:.0f}/h: ${total:,.0f}, ${total / s['ITEMS']:.2f} an item")
