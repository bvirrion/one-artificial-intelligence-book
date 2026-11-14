"""Exercise 5: offer B's expected four-year value as the yearly chance of a liquidity event
changes, with s05's seven-year forfeiture, against A's 1,600k; and the grant B would need for the
same expected value. Expected values in closed form: the price has no expected gain."""
from common import step

s = step("s03_by_month.py")
a, b = s["offers"].values()
target = s["received"](a, 48)
for h in (0.05, 0.15, 0.30, 0.50):
    p = 1 - (1 - h) ** 7
    mean = 4 * int(b["salary"]) + int(b["grant"]) * p
    need = (target - 4 * int(b["salary"])) / p
    print(f"chance a year {h:.0%}: event within 7 years {p:.0%}; B expected {mean / 1000:5.0f}k; "
          f"grant needed {need / 1000:5.0f}k")
