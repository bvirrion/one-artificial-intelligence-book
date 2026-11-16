"""Exercise 6: the busiest hour of the year, in orders per second."""
from lab.shopworld import make_world

o = make_world(seed=0).orders
per_hour = o.groupby(o.ts // 3600).size()
print(f"busiest hour {per_hour.max()} orders, {per_hour.max() / 3600:.3f} per second; "
      f"mean hour {per_hour.mean():.1f}")
