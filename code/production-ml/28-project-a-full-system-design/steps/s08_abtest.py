"""Stage 6: the pre-registered A/B test, in lab.expsim's tools: assignment, sample-ratio
check, the goal, a guardrail, and an always-valid interval at each daily look
(chapter 28)."""
import numpy as np
import subshop as shop
from lab import expsim
from s01_brief import DESIGN

PLAN = {"unit": "shopper", "salt": "substitutes-1", "days": "92-105",
        "goal": "revenue recovered per out-of-stock order",
        "minimum effect": DESIGN["minimum effect on revenue per out-of-stock order"],
        "guardrail": "share of substitutes taken that come back, at most +10 %",
        "tau": 1.0}
ranker = shop.train_ranker()
arm = expsim.assign(np.arange(shop.WORLD.n_users), PLAN["salt"])
n = shop.WORLD.n_users
revenue, orders, took, returned = (np.zeros((14, n)) for _ in range(4))
for k, d in enumerate(range(92, 106)):
    users, wanted, day = shop.events(2_000, d, d + 1, seed=300 + d)
    slates = shop.old_rule(wanted, day)
    new = (arm[users] == 1) & shop.KNOWN[wanted]
    slates[new] = shop.rank(ranker, users[new], wanted[new],
                            shop.candidates(wanted[new], day[new]))
    _, taken = shop.show(users, wanted, slates, day, seed=400 + d)
    got = np.where(taken >= 0, slates[np.arange(len(taken)), taken], -1)
    back = (got >= 0) & (np.random.default_rng(d).random(len(got))
                         < shop.WORLD.return_rate[got])
    np.add.at(revenue[k], users, np.where(got >= 0, shop.PRICE[got], 0))
    np.add.at(orders[k], users, 1)
    np.add.at(took[k], users, got >= 0)
    np.add.at(returned[k], users, back)
revenue, orders, took, returned = (x.cumsum(axis=0)
                                   for x in (revenue, orders, took, returned))


def per_order(num, den, a):
    """Each shopper's share of the ratio num / den, linearised (chapter 26's delta
    method): the arm means of z are the arms' ratios, their variance the ratio's."""
    z = np.empty(len(num))
    for g in (0, 1):
        m = a == g
        ratio = num[m].sum() / den[m].sum()
        z[m] = ratio + (num[m] - ratio * den[m]) / den[m].mean()
    return z


print(f"plan: {PLAN}")
print("day  shoppers  revenue per order: control  treatment  difference [95 %]"
      "  always-valid [95 %]")
for k in range(14):
    seen = orders[k] > 0
    a = arm[seen]
    z = per_order(revenue[k, seen], orders[k, seen], a)
    r = expsim.difference(z, a)
    v = z[a == 0].var(ddof=1) + z[a == 1].var(ddof=1)  # one pair's variance
    m = min(np.sum(a == 0), np.sum(a == 1))
    t2 = PLAN["tau"] ** 2
    half = np.sqrt(2 * v * (v + m * t2) / (m**2 * t2)
                   * (np.log(1 / 0.05) + 0.5 * np.log((v + m * t2) / v)))
    print(f"{92 + k:3d} {seen.sum():9,d} {r.control:25.3f} {r.treatment:10.3f}"
          f" {r.estimate:+7.3f} [{r.low:+.3f}, {r.high:+.3f}]"
          f" [{r.estimate - half:+.3f}, {r.estimate + half:+.3f}]")
chi2, p = expsim.srm(a)
lift, low = r.estimate / r.control, (r.estimate - half) / r.control
ords = [orders[-1, seen][a == g].mean() for g in (0, 1)]
both = took[-1, seen] > 0  # the guardrail's ratio is per substitute taken
back = per_order(returned[-1, seen][both], took[-1, seen][both], a[both])
g = expsim.difference(back, a[both])
print(f"sample ratio: {np.sum(a == 0):,} and {np.sum(a == 1):,}, p = {p:.2f}; "
      f"orders per shopper {ords[0]:.2f} and {ords[1]:.2f}")
print(f"goal: {lift:+.1%}, always-valid lower bound {low:+.1%}, minimum "
      f"{PLAN['minimum effect']:+.0%}; guardrail: returned {g.control:.4f} -> "
      f"{g.treatment:.4f}, {g.estimate / g.control:+.1%} [{g.low / g.control:+.1%}, "
      f"{g.high / g.control:+.1%}]")
ship = low > PLAN["minimum effect"] and g.high / g.control < 0.10
print("decision:", "ship" if ship else "do not ship")
