"""What ch. 26 relies on, on small constructed inputs and a small simulated product
(no assistant is loaded: the solve rates are given): the delta method's ratio reduces
to the naive formula with one observation per user and matches a bootstrap over users;
the simulator sends only arm 1, and only from the launch week, to the new version;
everyone eligible was a customer when the test started; and a conversation never has
more than four replies, nor more ratings than replies."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import product  # noqa: E402

OLD = np.array([0.9, 1.0, 0.6, 0.7, 0.9, 1.0])
NEW = OLD - 0.05


def test_ratio_is_naive_with_one_observation_per_user():
    rng = np.random.default_rng(0)
    x = (rng.random(4000) < 0.6).astype(float)
    arm = np.repeat([0, 1], 2000)
    r = product.ratio(x, np.ones(4000), arm)
    p = [x[arm == a].mean() for a in (0, 1)]
    naive = np.sqrt(sum(q * (1 - q) / 1999 for q in p))
    assert np.isclose(r.estimate, p[1] - p[0]) and np.isclose(r.se, naive, rtol=1e-6)
    assert r.low < r.estimate < r.high and 0 <= r.p <= 1


def test_ratio_matches_a_bootstrap_over_users():
    rng = np.random.default_rng(1)
    n = rng.integers(1, 10, 3000).astype(float)  # replies per user
    x = rng.binomial(n.astype(int), rng.beta(2, 2, 3000)).astype(float)  # clustered
    arm = np.zeros(3000, int)
    arm[1500:] = 1
    r = product.ratio(x, n, arm)
    boots = []
    for _ in range(400):
        i = np.r_[rng.integers(0, 1500, 1500), rng.integers(1500, 3000, 1500)]
        boots.append(x[i][1500:].sum() / n[i][1500:].sum()
                     - x[i][:1500].sum() / n[i][:1500].sum())
    assert abs(np.std(boots) / r.se - 1) < 0.15


def small():
    arm = np.arange(3000) % 2
    return product.simulate(OLD, NEW, users=3000, arm=arm, seed=3), arm


def test_only_arm_one_from_launch_gets_the_new_version():
    (conv, people), arm = small()
    new = conv["new"]
    assert not new[conv["week"] < product.LAUNCH].any()
    assert np.all(arm[conv["user"][new]] == 1)
    late = (conv["week"] >= product.LAUNCH) & (arm[conv["user"]] == 1)
    assert np.array_equal(new, late)
    conv0, _ = product.simulate(OLD, NEW, users=3000, seed=3)
    assert not conv0["new"].any()


def test_conversations_are_well_formed():
    (conv, people), _ = small()
    assert conv["messages"].min() == 1 and conv["messages"].max() <= 4
    assert np.all(conv["rated"] <= conv["messages"]) and np.all(conv["ups"] <= conv["rated"])
    signup = people["signup"]
    assert np.all(conv["week"] >= signup[conv["user"]])
    first = np.zeros(3000, bool)
    first[conv["user"][conv["week"] == signup[conv["user"]]]] = True
    assert first.all()  # every customer has a conversation in their sign-up week


def test_eligible_users_were_here_at_the_launch():
    (conv, people), _ = small()
    before = conv["week"] < product.LAUNCH
    seen_before = np.zeros(3000, bool)
    seen_before[conv["user"][before]] = True
    late = people["signup"] >= product.LAUNCH
    assert np.all(people["eligible"][late])
    gone = ~people["eligible"]
    assert np.all(seen_before[gone])  # left before the test started
    test_weeks = conv["week"] >= product.LAUNCH
    assert not np.isin(np.flatnonzero(gone), conv["user"][test_weeks]).any()


def test_per_user_sums():
    conv = {"user": np.array([0, 2, 2, 1]), "week": np.array([0, 1, 1, 2]),
            "solved": np.array([1, 1, 0, 1])}
    assert np.array_equal(product.per_user(conv, "solved", [1, 2], users=4), [0, 1, 1, 0])
    assert np.array_equal(product.per_user(conv, None, [1], users=4), [0, 0, 2, 0])
