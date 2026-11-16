"""An experiment on users: the generated shop's traffic for 14 days (chapter 22)."""
import numpy as np
from lab import expsim
from lab.evalstats import items_for_power

traffic = expsim.make_traffic(seed=0)  # 100,000 users arriving over 14 days, seeded
sessions = expsim.run(traffic)  # everyone sees the current checkout page
users = expsim.per_user(sessions, traffic.n)
SALT = "checkout-v2"  # one salt per experiment
arm = expsim.assign(traffic.user, SALT)  # 0 control, 1 treatment
revenue = np.sort(users["revenue"])[::-1]
top = {share: revenue[: int(share * traffic.n)].sum() / revenue.sum()
       for share in (0.001, 0.01, 0.1)}
print("share of revenue from the top 0.1 %, 1 % and 10 % of users: "
      + ", ".join(f"{v:.3f}" for v in top.values()))
for metric in ("converted", "revenue"):
    y = users[metric]
    mean, sd = y.mean(), y.std(ddof=1)
    d = expsim.difference(y, arm, relative=True)
    n = items_for_power(np.sqrt(2) * sd, 0.01 * mean)  # two arms: the pair's sd
    print(f"{metric}: mean {mean:.4f}, sd {sd:.3f}, {sd / mean:.2f} times the mean;\n"
          f"  no treatment, lift {d.estimate:+.4f} +/- {d.high - d.estimate:.4f}; "
          f"a 1 % lift needs {n:,} users an arm")
