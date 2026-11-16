import numpy as np
from lab.shopworld import make_world

o = make_world(seed=0).orders
cb = o[o.chargeback == 1]
delay = cb.label_day - cb.day  # days from the order to its chargeback
print(f"{len(cb):,} chargebacks on {o.is_fraud.sum():,} frauds "
      f"and {len(o) - o.is_fraud.sum():,} good orders")
print(f"from frauds: {cb.is_fraud.mean():.1%}; frauds never charged back: "
      f"{1 - o[o.is_fraud == 1].chargeback.mean():.1%}")
q = np.percentile(delay, [10, 50, 90, 99])
print("delay in days, percentiles 10/50/90/99:", ", ".join(f"{v:.1f}" for v in q))
for d in (7, 14, 30, 45, 60):
    print(f"known within {d:2d} days: {(delay <= d).mean():6.1%}")
