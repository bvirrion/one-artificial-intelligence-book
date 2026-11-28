"""Exercise 26.8: water flow for racks of 20 to 160 kW (stated loads, not published racks) at a
rise of 5, 10 and 20 K; and the air flow at 15 K. Published heat capacities; arithmetic."""
import common  # noqa: F401
from published import AIR_J_PER_M3K, WATER_J_PER_M3K

print("rack kW   water l/s at 5 K, 10 K, 20 K    air m^3/s at 15 K")
for kw in (20, 40, 80, 160):
    water = [kw * 1e3 / (WATER_J_PER_M3K * rise) * 1000 for rise in (5, 10, 20)]
    print(f"{kw:6}   {water[0]:6.2f} {water[1]:6.2f} {water[2]:6.2f}          "
          f"{kw * 1e3 / (AIR_J_PER_M3K * 15):6.2f}")
