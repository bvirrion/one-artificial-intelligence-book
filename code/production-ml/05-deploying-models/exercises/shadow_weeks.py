"""Exercise 6: the shadow comparison of s08, week by week over the test days."""
import numpy as np
from deploy import o, per_order_cost, scores, y

p1, m1 = scores([])
p2, m2 = scores(["card_orders_24h"])
b1, b2 = p1 >= m1["threshold"], p2 >= m2["threshold"]
fraud = y == 1
print("week  orders  differ  prod-only (frauds)  shadow-only (frauds)")
rows = []
for start in range(270, 365, 7):
    wk = o.day.between(start, start + 6).to_numpy()
    only1, only2 = wk & b1 & ~b2, wk & b2 & ~b1
    rows.append((only1.sum() + only2.sum(), (fraud & only2).sum() + (~fraud & only1).sum()))
    print(f"{start:4d}  {wk.sum():6,}  {only1.sum() + only2.sum():6d}  {only1.sum():9d} ({(fraud & only1).sum():2d})"
          f"  {only2.sum():11d} ({(fraud & only2).sum():2d})")
differ, right = np.array(rows).sum(axis=0)
print(f"all weeks: {differ} disagreements, shadow right on {right} ({right / differ:.0%})")
test = (o.day >= 270).to_numpy()
d = (b1 != b2)[test]
c1, c2 = per_order_cost(p1, test, m1["threshold"]), per_order_cost(p2, test, m2["threshold"])
print(f"lost on the disagreements: production ${c1[d].sum():,.0f}, shadow ${c2[d].sum():,.0f}")
