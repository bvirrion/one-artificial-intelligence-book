"""An experiment on users: the generated shop's traffic for 14 days (chapter 22)."""
import numpy as np
from lab import expsim

traffic = expsim.make_traffic(seed=0)  # 100,000 users arriving over 14 days, seeded
sessions = expsim.run(traffic)  # everyone sees the current checkout page
users = expsim.per_user(sessions, traffic.n)
SALT = "checkout-v2"  # one salt per experiment
arm = expsim.assign(traffic.user, SALT)  # 0 control, 1 treatment
count = np.bincount(arm)
chi2, p = expsim.srm(arm)
print(f"control {count[0]:,}, treatment {count[1]:,}: "
      f"chi-square {chi2:.3f}, p = {p:.3f}")
again = expsim.assign(traffic.user, SALT)
other = expsim.assign(traffic.user, "search-ranking-v7")
print(f"same salt again: {np.mean(again == arm):.3f} of users keep their arm; "
      f"another experiment's salt: {np.mean(other == arm):.3f}")
for name, x in (("spend before", traffic.pre_spend), ("bots", traffic.bot),
                ("arrival day", traffic.arrival)):
    print(f"  {name:12s} control {x[arm == 0].mean():7.3f}, "
          f"treatment {x[arm == 1].mean():7.3f}")
