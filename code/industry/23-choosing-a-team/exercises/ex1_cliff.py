"""Exercise 1: what leaving one month before the cliff costs, for both offers; and B again with the
six-month cliff of one private lab's filed option terms from January 2026 (12.5 % at six months,
then monthly)."""
from common import step

s = step("s03_by_month.py")
a, b = s["offers"].values()
for o in (a, b):
    lost = s["received"](o, 12) - s["received"](o, 11)
    print(f"{o['offer']:10} at month 11 {s['received'](o, 11):9,.0f}, at month 12 {s['received'](o, 12):9,.0f}; "
          f"the twelfth month is worth {lost:9,.0f}")
b6 = {**b, "cliff_months": "6"}
print(f"B with a six-month cliff, at month 11: {s['received'](b6, 11):9,.0f}")
