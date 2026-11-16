"""Exercise 8: a discount on a limited stock. Each day the shop can fill only as many
orders as it filled on that day with no treatment, plus 2 %; beyond that, orders are
cancelled at random, whichever arm placed them."""
import numpy as np
from abkit import N, expsim, traffic

DISCOUNT = expsim.Effect(conversion=0.20)  # 20 % more sessions end in an order
base = expsim.run(traffic)
STOCK = np.ceil(1.02 * np.bincount(base.day[base.order], minlength=traffic.days))


def orders(arm, seed=0):
    """Orders per user once each day's stock has run out."""
    s = expsim.run(traffic, arm, DISCOUNT)
    rng = np.random.default_rng([seed, 2208])
    kept = s.order.copy()
    for d in range(traffic.days):
        placed = np.flatnonzero(s.order & (s.day == d))
        if len(placed) > STOCK[d]:
            kept[rng.choice(placed, len(placed) - int(STOCK[d]), replace=False)] = False
    return np.bincount(s.user, kept, minlength=N), np.bincount(s.user, s.order,
                                                                 minlength=N)


arm = expsim.assign(traffic.user, "discount")
filled, placed = orders(arm)
test = expsim.difference(filled, arm, relative=True)
print(f"A/B test, orders filled: lift {test.estimate:+.4f} [{test.low:+.4f}, "
      f"{test.high:+.4f}]")
print(f"A/B test, orders placed: lift "
      f"{expsim.difference(placed, arm, relative=True).estimate:+.4f}")
everyone, _ = orders(np.ones(N, int))
nobody = np.bincount(base.user, base.order, minlength=N)
print(f"everyone treated against nobody: orders filled {everyone.sum():,} against "
      f"{nobody.sum():,}, lift {everyone.sum() / nobody.sum() - 1:+.4f}")
print(f"control in the test against nobody: {filled[arm == 0].mean():.4f} against "
      f"{nobody[arm == 0].mean():.4f} orders a user")
