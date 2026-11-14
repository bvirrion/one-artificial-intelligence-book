"""Exercise 3: the value left on the books when the cluster of s04 is retired early, for each
written life and each actual service life."""
from common import step

s = step("s04_depreciation.py")
for life in (4, 5, 6):
    left = [s["PRICE"] - sum(s["straight_line"](s["PRICE"], life, service)) for service in (3, 4, 5)]
    print(f"written life {life}: left at retirement after 3, 4, 5 years: "
          + ", ".join(f"${v / 1e6:.0f}M" for v in left))
