"""Exercise 8: blocked orders never get a label. What does passing a random 2 % of them cost and buy?"""
import numpy as np
from deploy import o, scores, y

p, m = scores(["card_orders_24h"])
test = (o.day >= 270).to_numpy()
block = test & (p >= m["threshold"])
fraud, amount = y == 1, o.amount.to_numpy()
rng = np.random.default_rng(0)
explore = block & (rng.random(len(o)) < 0.02)  # passed anyway, so that their outcome is seen
print(f"test orders {test.sum():,}; blocked {block.sum():,}, of which fraud {(block & fraud).sum():,}")
print(f"explored {explore.sum()}: frauds let through {(explore & fraud).sum()}, "
      f"extra cost ${(amount[explore & fraud] + 15).sum() - 25 * (explore & ~fraud).sum():,.0f} "
      f"(${1000 * ((amount[explore & fraud] + 15).sum() - 25 * (explore & ~fraud).sum()) / test.sum():.1f}"
      " per 1,000 orders)")
print(f"labels gained: {explore.sum()} outcomes on blocked orders in {o.day[test].nunique()} days")
