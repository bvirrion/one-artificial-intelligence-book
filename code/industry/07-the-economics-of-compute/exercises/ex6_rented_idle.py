"""Exercise 6: the break-even utilisation when rented capacity is itself idle part of the
time, as a cluster held for a term is."""
from common import step

s = step("s08_breakeven.py")
for rented_use in (1.0, 0.9, 0.7):
    print(f"rented capacity useful {rented_use:.0%}: " + ", ".join(
        f"own {life} yr breaks even at {rented_use * s['own'][life] / s['RENT']['256-GPU cluster']:.0%}"
        for life in (5, 6)))
