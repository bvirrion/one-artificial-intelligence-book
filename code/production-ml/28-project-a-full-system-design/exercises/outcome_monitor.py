"""Exercise: how long the take rate takes to show s07's fault, against the input check."""
import numpy as np
import subshop as shop
from scipy import stats

ranker = shop.train_ranker()
users, wanted, day = shop.events(20_000, 106, 113, seed=31)
keep = shop.KNOWN[wanted]
users, wanted, day = users[keep], wanted[keep], day[keep]
cands = shop.candidates(wanted, day)
lost = np.where(np.random.default_rng(0).random(len(users)) < 0.6, -1, users)
rate = {name: shop.take_rate(users, wanted, shop.rank(ranker, seen, wanted, cands),
                             day).mean()
        for name, seen in (("healthy", users), ("fault", lost))}
p0, p1 = rate["healthy"], rate["fault"]
z = stats.norm.ppf(0.99) + stats.norm.ppf(0.8)
n_take = z**2 * (p0 * (1 - p0) + p1 * (1 - p1)) / (p0 - p1) ** 2
q0, q1 = 0.002, 0.6  # requests with no history: before and after the fault
n_input = z**2 * (q0 * (1 - q0) + q1 * (1 - q1)) / (q1 - q0) ** 2
print(f"expected take rate: healthy {p0:.4f}, with the fault {p1:.4f}")
print(f"events after the fault for a one-sided test at 1 % with power 0.8: take rate "
      f"{n_take:,.0f}; share with no history {n_input:,.1f}")
print(f"at 3,000 events a day: {n_take / 3000:.1f} days against "
      f"{n_input / 3000 * 24 * 60:.1f} minutes")
