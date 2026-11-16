"""An experiment on users: the generated shop's traffic for 14 days (chapter 22)."""
import numpy as np
from lab import expsim

traffic = expsim.make_traffic(seed=0)  # 100,000 users arriving over 14 days, seeded
sessions = expsim.run(traffic)  # everyone sees the current checkout page
users = expsim.per_user(sessions, traffic.n)
SALT = "checkout-v2"  # one salt per experiment
arm = expsim.assign(traffic.user, SALT)  # 0 control, 1 treatment
NEW_PAGE = expsim.Effect(conversion=0.05)  # 5 % more sessions end in an order
test = expsim.per_user(expsim.run(traffic, arm, NEW_PAGE), traffic.n)
keep = expsim.bot_filter(traffic, arm, broken_arm=1)  # the new page breaks the beacon
count = np.bincount(arm[keep])
chi2, p = expsim.srm(arm[keep])
print(f"after the bot filter: control {count[0]:,}, treatment {count[1]:,} "
      f"({count[1] / count[0] - 1:+.3f}); chi-square {chi2:.1f}, p = {p:.1e}")
working = expsim.bot_filter(traffic, arm)  # the filter as it should be: no broken arm
both = [expsim.per_user(expsim.run(traffic, np.full(traffic.n, a), NEW_PAGE),
                       traffic.n)["converted"][~traffic.bot].mean() for a in (0, 1)]
print(f"the truth, every person seen in both arms: lift {both[1] / both[0] - 1:+.4f}")
print("lift in conversion (relative)     estimate   95 % interval        p")
for name, who in (("people only (the simulator's)", ~traffic.bot),
                  ("everyone, no filter", np.ones(traffic.n, dtype=bool)),
                  ("filter working in both arms", working),
                  ("filter broken by the new page", keep)):
    d = expsim.difference(test["converted"][who], arm[who], relative=True)
    print(f"  {name:30s} {d.estimate:+.4f}  [{d.low:+.4f}, {d.high:+.4f}]  {d.p:.4f}")
