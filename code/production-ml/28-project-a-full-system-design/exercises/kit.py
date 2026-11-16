"""Shared by chapter 28's exercises: the test of s08 as functions."""
import numpy as np


def run_test(arm, treat, days=range(92, 106), per_day=2_000):
    """Cumulative per-shopper revenue, orders, takes and returns over the test's days.
    treat(users, wanted, day) gives the treatment arm's slates for its known items."""
    import subshop as shop  # here, so that the statistics below load without the world
    n = shop.WORLD.n_users
    out = {k: np.zeros((len(days), n)) for k in ("revenue", "orders", "took", "back",
                                                  "dearer")}
    for k, d in enumerate(days):
        users, wanted, day = shop.events(per_day, d, d + 1, seed=300 + d)
        slates = shop.old_rule(wanted, day)
        new = (arm[users] == 1) & shop.KNOWN[wanted]
        if new.any():
            slates[new] = treat(users[new], wanted[new], day[new])
        _, taken = shop.show(users, wanted, slates, day, seed=400 + d)
        got = np.where(taken >= 0, slates[np.arange(len(taken)), taken], -1)
        rng = np.random.default_rng(d)
        back = (got >= 0) & (rng.random(len(got)) < shop.WORLD.return_rate[got])
        dearer = (got >= 0) & (shop.PRICE[got] > shop.PRICE[wanted])
        np.add.at(out["revenue"][k], users, np.where(got >= 0, shop.PRICE[got], 0))
        np.add.at(out["orders"][k], users, 1)
        np.add.at(out["took"][k], users, got >= 0)
        np.add.at(out["back"][k], users, back)
        np.add.at(out["dearer"][k], users, dearer)
    return {k: v.cumsum(axis=0) for k, v in out.items()}


def per_order(num, den, a):
    """s08's linearised ratio: arm means are the ratios, variance the ratio's."""
    z = np.empty(len(num))
    for g in (0, 1):
        m = a == g
        ratio = num[m].sum() / den[m].sum()
        z[m] = ratio + (num[m] - ratio * den[m]) / den[m].mean()
    return z


def always_valid_half(z, a, tau=1.0, alpha=0.05):
    """Half-width of s08's always-valid interval for the difference in means of z."""
    v = z[a == 0].var(ddof=1) + z[a == 1].var(ddof=1)
    m, t2 = min(np.sum(a == 0), np.sum(a == 1)), tau**2
    return np.sqrt(2 * v * (v + m * t2) / (m**2 * t2)
                   * (np.log(1 / alpha) + 0.5 * np.log((v + m * t2) / v)))
