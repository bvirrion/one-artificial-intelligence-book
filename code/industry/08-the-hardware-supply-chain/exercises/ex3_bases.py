"""Exercise 3: the same quarter of HBM on two bases, revenue and shipments."""
from common import step

s = step("s02_hhi.py")
rev = {r["firm"]: r["share"] for r in s["groups"]["HBM", "revenue", "2025Q2"]}
ship = {r["firm"]: r["share"] for r in s["groups"]["HBM", "shipments", "2025Q2"]}
for firm in rev:
    print(f"{firm:9} revenue {rev[firm]:3.0f}%  shipments {ship[firm]:3.0f}%  "
          f"ratio {rev[firm] / ship[firm]:.2f}")
print(f"HHI revenue {s['hhi'](rev.values())[0]:,.0f}, shipments {s['hhi'](ship.values())[0]:,.0f}")
