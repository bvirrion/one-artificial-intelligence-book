"""The heat of one rack of four eight-GPU servers at their published maximum, and the flow of
air or of water that carries it away at a given temperature rise: heat = flow x volumetric
heat capacity x rise. Published power and heat capacities; the rises are design choices."""
from published import AIR_J_PER_M3K, DGX_H100_MAX_W, WATER_J_PER_M3K

rack_w = 4 * DGX_H100_MAX_W
print(f"one rack of four servers: {rack_w / 1e3:.1f} kW")
for name, c, rise in (("air", AIR_J_PER_M3K, 15), ("water", WATER_J_PER_M3K, 10)):
    print(f"{name:5} warmed by {rise:2} K: {rack_w / (c * rise) * 1000:8,.2f} litres a second")
print(f"water holds {WATER_J_PER_M3K / AIR_J_PER_M3K:,.0f} times the heat of air "
      f"per volume and degree")
