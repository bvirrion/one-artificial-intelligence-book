"""Exercise 7: route the canary by order or by card, under 20 salts: how much does the estimate move?"""
import hashlib

import numpy as np
from deploy import o, per_order_cost, scores

p1, m1 = scores([])
p2, m2 = scores(["card_orders_24h"])
test = (o.day >= 270).to_numpy()
c1, c2 = per_order_cost(p1, test, m1["threshold"]), per_order_cost(p2, test, m2["threshold"])
t = o[test]
for unit in ("order_id", "card_id"):
    diffs = []
    for salt in range(20):
        h = np.array([int(hashlib.sha256(f"{salt}:{k}".encode()).hexdigest(), 16) % 100 < 5
                      for k in t[unit]])
        diffs.append(1000 * (c2[h].mean() - c1[~h].mean()))
    print(f"by {unit:8s}: canary - control over 20 salts: mean {np.mean(diffs):+.0f}, "
          f"spread (sd) {np.std(diffs, ddof=1):.0f} dollars per 1,000")
print(f"true difference on all test orders: {1000 * (c2.mean() - c1.mean()):+.0f}")
