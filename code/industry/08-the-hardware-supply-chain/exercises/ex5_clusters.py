"""Exercise 5: facility power of clusters of three sizes, and how many of the largest the US
projection's growth to 2028 would supply."""
from common import step

s = step("s05_site.py")
for gpus in (10_000, 100_000, 1_000_000):
    print(f"{gpus:>9,} GPUs: " + ", ".join(f"PUE {pue}: {s['site'](gpus, pue)[0]:,.0f} MW"
                                          for pue in (1.09, 1.3)))
_, twh = s["site"](1_000_000, 1.3)
for high in (325, 580):
    added = high - s["US_2023"]
    print(f"US 2023 to 2028 at {high} TWh: +{added:.0f} TWh = {added / twh:.1f} clusters of a million"
          " GPUs at full draw")
