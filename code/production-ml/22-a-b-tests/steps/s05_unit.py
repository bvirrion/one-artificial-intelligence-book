"""An experiment on users: the generated shop's traffic for 14 days (chapter 22)."""
import numpy as np
from lab import expsim
from lab.evalstats import clustered_se
from scipy import stats

traffic = expsim.make_traffic(seed=0)  # 100,000 users arriving over 14 days, seeded
sessions = expsim.run(traffic)  # everyone sees the current checkout page
users = expsim.per_user(sessions, traffic.n)
SALT = "checkout-v2"  # one salt per experiment
arm = expsim.assign(traffic.user, SALT)  # 0 control, 1 treatment
orders = sessions.order.astype(float)  # one row per session: did it end in an order?


def clustered(arm):
    """Treatment minus control in orders per session, with a standard error that
    treats each user's sessions as one cluster (chapter 2 of Book 11), and its p."""
    diff, var = 0.0, 0.0
    for a, sign in ((0, -1), (1, 1)):
        mine = arm == a
        n, total = users["sessions"][mine], users["orders"][mine]
        mean = total.sum() / n.sum()
        c = len(n)
        var += c / (c - 1) * ((total - mean * n) ** 2).sum() / n.sum() ** 2
        diff += sign * mean
    return diff, np.sqrt(var), 2 * stats.norm.sf(abs(diff) / np.sqrt(var))


aa = expsim.assign(traffic.user, "aa-0")
mine = aa[sessions.user] == 0
naive_se = orders[mine].std(ddof=1) / np.sqrt(mine.sum())
print(f"one A/A test, control: naive se {naive_se:.6f}, "
      f"clustered se {clustered_se(orders[mine], sessions.user[mine]):.6f}")
naive, fixed = [], []
for k in range(1_000):  # 1,000 A/A tests, randomised by user
    aa = expsim.assign(traffic.user, f"aa-{k}")
    naive.append(expsim.difference(orders, aa[sessions.user]).p)  # sessions as units
    fixed.append(clustered(aa)[2])
for name, p in (("sessions as independent", naive), ("clustered by user", fixed)):
    share = np.mean(np.array(p) < 0.05)
    print(f"  {name:24s} A/A tests with p below 0.05: {share:.3f}")
