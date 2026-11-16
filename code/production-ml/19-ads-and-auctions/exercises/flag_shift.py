"""When does the monitor of section 19.3 flag adv 18 on day 5? Cumulative predicted
clicks and z, by blocks of 10,000 impressions, the largest |z| of the others, and the
first block where adv 18's z is below -3."""
import numpy as np
from adkit import upto

S = upto("s05_calibration", 'print(f"held-out days')
d = S.day5
first = None
print("impressions   adv 18: predicted  clicks       z   largest |z| of the others")
for n in range(10_000, 200_001, 10_000):
    g = d.iloc[:n].groupby("adv")[["pred", "click"]].sum()
    z = (g.click - g.pred) / np.sqrt(g.pred)
    if first is None and z[18] < -3:
        first = n
    if n <= 60_000 or n % 50_000 == 0:
        print(f"{n:11,d} {g.pred[18]:18.1f} {g.click[18]:7.0f} {z[18]:7.2f} "
              f"{z.drop(18).abs().max():17.2f} (adv {z.drop(18).abs().idxmax()})")
print(f"adv 18 first beyond -3 after {first:,} impressions")
