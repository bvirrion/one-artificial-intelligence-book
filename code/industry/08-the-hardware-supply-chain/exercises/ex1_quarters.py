"""Exercise 1: the HBM index on the revenue basis in each of five quarters, and the leader's share."""
from common import step

s = step("s02_hhi.py")
for (stage, basis, period), g in s["groups"].items():
    if stage == "HBM" and basis == "revenue":
        shares = {r["firm"]: r["share"] for r in g}
        print(f"{period}: HHI {s['hhi'](shares.values())[0]:,.0f}; SK hynix {shares['SK hynix']:.0f}%,"
              f" Samsung {shares['Samsung']:.0f}%, Micron {shares['Micron']:.0f}%")
