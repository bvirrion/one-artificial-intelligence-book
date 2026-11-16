import textwrap

import numpy as np
from lab.shopworld import make_world

w = make_world(seed=0)  # a year of the generated shop
o = w.orders
print(w.describe())
print(textwrap.fill("columns: " + ", ".join(o.columns), 90))
print("knobs:", w.knobs)
month = o.day * 12 // 365
print("fraud by month:", " ".join(f"{r:.2%}" for r in o.groupby(month).is_fraud.mean()))
cb = o[o.chargeback == 1]
delay = cb.label_day - cb.ts / 86400 - 5 / 24  # days from order to chargeback
q = np.percentile(delay, [10, 50, 90, 99])
print("chargeback delay, days: p10 {:.1f}  median {:.1f}  p90 {:.1f}  p99 {:.1f}"
      .format(*q))
print(f"fraud never charged back {1 - cb.is_fraud.sum() / o.is_fraud.sum():.1%}; "
      f"chargebacks on good orders {(cb.is_fraud == 0).sum()}")
