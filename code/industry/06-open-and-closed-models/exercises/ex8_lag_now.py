"""Exercise 8: the lag at each date: how long before that date the closed models first
reached the largest open-weight compute of that date."""
from datetime import date

from common import step

s = step("s06_gap.py")
for year in range(2020, 2027):
    for month in (1, 7):
        when = date(year, month, 1)
        seen = [r for r in s["rows"] if r["day"] <= when]
        best_open = max(r["flop"] for r in seen if r["open"])
        reached = min(r["day"] for r in seen if not r["open"] and r["flop"] >= best_open)
        lag = (when - reached).days / 30.44
        print(f"{when}: open best {best_open:.1e}, closed reached it {reached}, lag {lag:5.1f} months")
when = date(2026, 11, 13)
best_open = max(r["flop"] for r in s["rows"] if r["open"])
reached = min(r["day"] for r in s["rows"] if not r["open"] and r["flop"] >= best_open)
print(f"{when}: open best {best_open:.1e}, closed reached it {reached}, "
      f"lag {(when - reached).days / 30.44:5.1f} months")
