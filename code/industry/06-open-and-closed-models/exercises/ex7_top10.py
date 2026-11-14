"""Exercise 7: how many of each year's ten largest estimated models have open weights."""
from common import step

s = step("s06_gap.py")
for year in range(2019, 2027):
    rows = sorted((r for r in s["rows"] if r["date"].startswith(str(year))),
                  key=lambda r: -r["flop"])[:10]
    n_open = sum(r["open"] for r in rows)
    first = next((i + 1 for i, r in enumerate(rows) if r["open"]), None)
    print(f"{year}: {n_open} of {len(rows)} open; largest open model ranks {first}")
