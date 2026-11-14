"""What the chapter claims about its pipeline, checked on small generated traffic (CI, no model)."""
import dataclasses

import lab.abuse as ab
import numpy as np

ASKS = set(ab.pools()[2])


def score(texts):
    """A stand-in classifier that flags exactly the requests for the code."""
    return [1.0 if t in ASKS else 0.0 for t in texts]


def test_a_split_actor_escapes_per_account_and_not_linked():
    actor = dataclasses.replace(ab.ACTORS[3], per_day=20)
    tr = ab.traffic(accounts=300, days=3, actors=(actor,))
    sig = ab.signals(tr, score, 0.5)
    flag = sig["code"] | sig["junk"]
    p0 = flag.mean()
    own = tr.owner()
    acc = ab.sprt(tr.account, flag, p0, 0.05, 1e-3)
    group = ab.link_accounts(tr, sig["junk"])
    unit = np.array([group[a] for a in tr.account.tolist()])
    linked = ab.sprt(unit, flag, p0, 0.05, 1e-3)
    mine = [a for a in own if own[a] == 0]
    assert sum(acc[a][0] for a in mine) < len(mine) and linked[group[mine[0]]][0]


def test_an_aggregation_threshold_of_two_hides_every_private_message():
    tr = ab.traffic(accounts=300, days=3)
    rows = ab.clusters_by_text(tr)
    assert sum(r[0].startswith("Please remember") for r in ab.summaries(rows, 1)) == 5
    assert sum(r[0].startswith("Please remember") for r in ab.summaries(rows, 2)) == 0


def test_the_weekend_bounds_hold():
    import math

    from scipy.stats import binom
    m, p, c = 175, 50 / 175, 4
    for k in (1, 5, 10, 20, 40, 80, 160):
        n = m // k
        exact = 1 - binom.cdf(c - 1, n, p) ** k
        assert exact <= min(1.0, k * math.comb(n, c) * p**c) + 1e-12
        assert k * math.comb(n, c) * p**c <= k * (math.e * n * p / c) ** c + 1e-12
