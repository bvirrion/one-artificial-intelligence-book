"""Exercise 5: on day 270, the share of each week's frauds already charged back, by the order's age."""
from lab.shopworld import make_world

w = make_world(seed=0)
o = w.orders
known = w.labels_known_at(270)
for age in (7, 14, 21, 28, 42, 56):
    m = (o.day >= 270 - age) & (o.day < 270 - age + 7) & (o.is_fraud == 1)
    print(f"orders {age - 6:2d}-{age:2d} days old: {known[m].mean():.0%} of frauds charged back")
