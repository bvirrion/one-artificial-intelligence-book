"""Exercise 5: what another place's range means. Midpoint ratios of a posting's other ranges
to its range for the three states, and the Canadian ranges at an assumed exchange rate."""
from collections import Counter

from common import step

CAD_PER_USD = 1.40                     # our round assumption for the exercise; check the day's rate
s = step("s05_places.py")
for (firm, tier, cur), b in s["ratios"].items():
    if sum(b.values()) < 3:
        continue
    q = [s["quantile"](b, x) for x in (.25, .5, .75)]
    line = f"{firm:9} {tier:31} {cur}  quartiles {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}"
    if cur == "CAD":
        line += f"; in dollars at {CAD_PER_USD}: median {q[1] / CAD_PER_USD:.2f}"
    print(line)
below = Counter()
for (_, tier, cur), b in s["ratios"].items():
    if cur == "USD" and tier != "same tier":
        below["below"] += sum(k for r, k in b.items() if r < 1)
        below["all"] += sum(b.values())
print(f"US ranges for other places below the three states': {below['below']} of {below['all']}")
