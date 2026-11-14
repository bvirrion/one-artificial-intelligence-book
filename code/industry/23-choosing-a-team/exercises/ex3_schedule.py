"""Exercise 3: offer B with an even schedule (25 % a year) against a back-loaded one (5, 15, 40 and
40 % a year), both vesting at each year's end: equity vested by month of leaving. Invented."""
from common import step

s = step("s03_by_month.py")
b = s["offers"]["B private"]
SCHEDULES = {"even": [25, 25, 25, 25], "back-loaded": [5, 15, 40, 40]}
for name, pcts in SCHEDULES.items():
    row = []
    for m in (12, 24, 36, 48):
        row.append(int(b["grant"]) * sum(pcts[: m // 12]) / 100)
    print(f"{name:12} " + "  ".join(f"m{m} {v / 1000:4.0f}k" for m, v in zip((12, 24, 36, 48), row, strict=True)))
