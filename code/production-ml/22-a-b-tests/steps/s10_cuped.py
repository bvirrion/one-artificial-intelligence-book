"""An experiment on users: the generated shop's traffic for 14 days (chapter 22)."""
import numpy as np
from lab import expsim
from lab.evalstats import items_for_power

traffic = expsim.make_traffic(seed=0)  # 100,000 users arriving over 14 days, seeded
sessions = expsim.run(traffic)  # everyone sees the current checkout page
users = expsim.per_user(sessions, traffic.n)
SALT = "checkout-v2"  # one salt per experiment
arm = expsim.assign(traffic.user, SALT)  # 0 control, 1 treatment
NEW_PAGE = expsim.Effect(conversion=0.05)  # 5 % more sessions end in an order
revenue = expsim.per_user(expsim.run(traffic, arm, NEW_PAGE), traffic.n)["revenue"]
adjusted = expsim.cuped(revenue, traffic.pre_spend)  # spend in the 28 days before
r = np.corrcoef(revenue, traffic.pre_spend)[0, 1]
print(f"correlation of revenue with the spend before: {r:.3f}; variance kept "
      f"{adjusted.var() / revenue.var():.3f} (1 - r^2 = {1 - r**2:.3f})")
for name, y in (("revenue", revenue), ("CUPED revenue", adjusted)):
    d = expsim.difference(y, arm, relative=True)
    n = items_for_power(np.sqrt(2) * y.std(ddof=1), 0.01 * y.mean())
    print(f"  {name:13s} lift {d.estimate:+.4f} [{d.low:+.4f}, {d.high:+.4f}], "
          f"p = {d.p:.3f}; 1 % needs {n:,} an arm")
plain = expsim.cuped(users["revenue"], traffic.pre_spend)  # no treatment at all
false = np.mean([expsim.difference(plain, expsim.assign(traffic.user, f"aa-{k}")).p
                 < 0.05 for k in range(1_000)])
print(f"1,000 A/A tests on CUPED revenue: p < 0.05 in {false:.3f}")
