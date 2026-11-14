"""Exercise 2: equity vesting in each year for offer A, with no refresh and with a refresh grant of
$100,000 a year from the end of year 1, each vesting monthly over four years from its grant."""
from common import step

s = step("s03_by_month.py")
a = s["offers"]["A public"]


def equity(m, refresh):
    grants = sum(refresh * min(1.0, (m - g) / 48) for g in range(12, 72, 12) if m > g)
    return int(a["grant"]) * s["vested"](a, m) + grants


for refresh in (0, 100_000):
    years = [equity(12 * y, refresh) - equity(12 * (y - 1), refresh) for y in range(1, 7)]
    print(f"refresh {refresh:>7,}: " + "  ".join(f"y{y} {v / 1000:4.0f}k" for y, v in enumerate(years, 1)))
