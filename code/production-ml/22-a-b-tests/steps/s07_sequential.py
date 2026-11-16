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


TAU = 0.01  # the mixture's scale: differences in conversion of about a point
SCHEDULES = (("day 14 only", [13]), ("days 7 and 14", [6, 13]),
             ("every other day", list(range(1, 14, 2))), ("every day", list(range(14))))


def p_sequential(diff, se, n, v):
    """The always-valid p-value after each look: it may only fall."""
    return np.minimum.accumulate(expsim.always_valid_p(diff, n, v, TAU))


aa = [looks(expsim.assign(traffic.user, f"aa-{k}")) for k in range(1_000)]
print("1,000 A/A tests, stopped at p < 0.05      naive   sequential")
for name, days in SCHEDULES:
    rates = [np.mean([(test(*x)[days] < 0.05).any() for x in aa])
             for test in (p_naive, p_sequential)]
    print(f"  {name:16s} {len(days):2d} looks {rates[0]:13.3f} {rates[1]:12.3f}")
LIFT = expsim.Effect(conversion=0.06)  # 6 % more sessions end in an order
fixed, naive, seq, stop = [], [], [], []
for k in range(200):  # 200 experiments with a real effect
    arm = expsim.assign(traffic.user, f"ab-{k}")
    run = expsim.per_user(expsim.run(traffic, arm, LIFT), traffic.n, days=DAYS)
    x = looks(arm, run["converted"])
    fixed.append(p_naive(*x)[-1] < 0.05)
    naive.append((p_naive(*x) < 0.05).any())
    hit = p_sequential(*x) < 0.05
    seq.append(hit.any())
    stop.append(np.argmax(hit) + 1 if hit.any() else DAYS)
print(f"200 tests of a 6 % lift: power of one look on day 14 {np.mean(fixed):.3f}; "
      f"naive daily looks {np.mean(naive):.3f};\n  sequential, daily looks "
      f"{np.mean(seq):.3f}, stopped on day {np.median(stop):.0f} at the median")
