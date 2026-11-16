"""An experiment on users: the generated shop's traffic for 14 days (chapter 22)."""
import numpy as np
import scipy.sparse as sp
from lab import expsim
from scipy import stats

traffic = expsim.make_traffic(seed=0)  # 100,000 users arriving over 14 days, seeded
sessions = expsim.run(traffic)  # everyone sees the current checkout page
users = expsim.per_user(sessions, traffic.n)
SALT = "checkout-v2"  # one salt per experiment
arm = expsim.assign(traffic.user, SALT)  # 0 control, 1 treatment
daily = expsim.per_user(sessions, traffic.n, days=traffic.days)["converted"]
DAYS = traffic.days


def looks(arm, metric=daily):
    """At the end of each day, over the users arrived by then: treatment minus control
    in mean `metric`, its standard error, the users an arm and the pair variance."""
    group = sp.csr_matrix((np.ones(traffic.n), (arm * DAYS + traffic.arrival,
                                                np.arange(traffic.n))),
                          shape=(2 * DAYS, traffic.n))  # (arm, arrival day) x user
    d = np.arange(DAYS)
    n = np.cumsum(np.asarray(group.sum(axis=1)).reshape(2, DAYS), axis=1)
    s1, s2 = (np.cumsum((group @ y).reshape(2, DAYS, DAYS), axis=1)[:, d, d]
              for y in (metric, metric**2))  # arrived by day d, summed at day d
    mean, var = s1 / n, (s2 - s1**2 / n) / (n - 1)
    return (mean[1] - mean[0], np.sqrt(var[0] / n[0] + var[1] / n[1]),
            np.minimum(n[0], n[1]), var[0] + var[1])


def p_naive(diff, se, *_):
    return 2 * stats.norm.sf(np.abs(diff) / se)


running = np.array([p_naive(*looks(expsim.assign(traffic.user, f"aa-{k}")))
                    for k in range(1_000)])
print("1,000 A/A tests, looking at the end of     tests stopped at p < 0.05")
for name, days in (("day 14 only", [13]), ("days 7 and 14", [6, 13]),
                   ("every other day", list(range(1, 14, 2))),
                   ("every day", list(range(14)))):
    stopped = (running[:, days] < 0.05).any(axis=1).mean()
    print(f"  {name:16s} {len(days):2d} looks {stopped:26.3f}")
k = int(np.argmax((running < 0.05).any(axis=1) & (running[:, -1] > 0.05)))
print(f"A/A test aa-{k}, p by day: " + " ".join(f"{p:.3f}" for p in running[k]))
