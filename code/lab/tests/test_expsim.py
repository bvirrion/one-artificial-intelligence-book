"""lab.expsim: the traffic is seeded and shaped as documented, a treatment changes only
what its effect says, hashing assignment is stable, balanced and independent across
salts, the SRM check and the differences are the textbook ones, CUPED keeps the mean
and removes 1 - r^2 of the variance, and the mSPRT p-value matches its formula."""
import numpy as np
import pytest
from lab import expsim
from scipy import stats

T = expsim.make_traffic(seed=1, users=8_000)


def test_traffic_is_seeded_and_shaped():
    again = expsim.make_traffic(seed=1, users=8_000)
    assert np.array_equal(T.arrival, again.arrival) and np.array_equal(T.buy, again.buy)
    assert T.n == 8_000 and T.days == expsim.DAYS
    assert 0 <= T.arrival.min() and T.arrival.max() < T.days
    assert abs(T.bot.mean() - 0.05) < 0.01 and (T.buy[T.bot] == 0).all()
    assert np.bincount(T.arrival)[0] > np.bincount(T.arrival)[-1]  # most arrive early
    assert (T.pre_spend >= 0).all()


def test_treatment_changes_only_its_effect():
    arm = expsim.assign(T.user, "x")
    base, none = expsim.run(T), expsim.run(T, arm)
    for f in ("user", "day", "order", "revenue", "latency_ms", "refund"):
        assert np.array_equal(getattr(base, f), getattr(none, f))
    slow = expsim.run(T, arm, expsim.Effect(latency_ms=50))
    treated = arm[slow.user] == 1
    assert np.allclose(slow.latency_ms - base.latency_ms, np.where(treated, 50.0, 0.0))
    assert np.array_equal(slow.order, base.order)
    more = expsim.run(T, arm, expsim.Effect(conversion=0.5))
    assert (more.order >= base.order).all() and not (more.order[~treated]
                                                     != base.order[~treated]).any()
    assert (base.day >= T.arrival[base.user]).all() and (base.day < T.days).all()


def test_per_user_totals_and_daily_cumulation():
    s = expsim.run(T)
    u = expsim.per_user(s, T.n)
    d = expsim.per_user(s, T.n, days=T.days)
    assert u["sessions"].sum() == len(s.user) and u["orders"].sum() == s.order.sum()
    assert np.allclose(d["revenue"][:, -1], u["revenue"])
    assert (np.diff(d["sessions"], axis=1) >= 0).all()
    assert np.array_equal(u["converted"], (u["orders"] > 0).astype(float))


def test_assignment_is_stable_balanced_and_independent():
    a, b = expsim.assign(T.user, "one"), expsim.assign(T.user, "two")
    assert np.array_equal(a, expsim.assign(T.user, "one"))
    assert abs(a.mean() - 0.5) < 0.02 and abs((a == b).mean() - 0.5) < 0.02
    x = expsim.bucket(T.user, "one")
    assert (0 <= x).all() and (x < 1).all() and stats.kstest(x, "uniform").pvalue > 0.001
    third = expsim.assign(T.user, "three", shares=(0.8, 0.2))
    assert abs(third.mean() - 0.2) < 0.02


def test_srm():
    chi2, p = expsim.srm(np.r_[np.zeros(5_000), np.ones(5_000)].astype(int))
    assert chi2 == pytest.approx(0.0) and p == pytest.approx(1.0)
    chi2, p = expsim.srm(np.r_[np.zeros(4_800), np.ones(5_200)].astype(int))
    assert chi2 == pytest.approx(16.0) and p < 1e-3


def test_difference_absolute_and_relative():
    rng = np.random.default_rng(0)
    y, arm = rng.normal(10, 2, 4_000), np.r_[np.zeros(2_000), np.ones(2_000)].astype(int)
    y[arm == 1] += 1
    d = expsim.difference(y, arm)
    t = stats.ttest_ind(y[arm == 1], y[arm == 0], equal_var=False)
    assert d.estimate == pytest.approx(y[arm == 1].mean() - y[arm == 0].mean())
    assert d.p == pytest.approx(t.pvalue, abs=1e-3)
    r = expsim.difference(y, arm, relative=True)
    assert r.estimate == pytest.approx(d.treatment / d.control - 1)
    assert r.se == pytest.approx(d.se / d.control, rel=0.1)
    assert r.low < r.estimate < r.high


def test_cuped():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 20_000)
    y = 3 + 0.6 * x + rng.normal(0, 0.8, 20_000)
    z = expsim.cuped(y, x)
    r = np.corrcoef(x, y)[0, 1]
    assert z.mean() == pytest.approx(y.mean())
    assert z.var() / y.var() == pytest.approx(1 - r**2, rel=1e-6)


def test_msprt_matches_its_formula_and_holds_its_level():
    diff, n, v, tau = 0.02, 2_000, 0.5, 0.01
    lam = np.sqrt(v / (v + n * tau**2)) * np.exp(n**2 * tau**2 * diff**2
                                                 / (2 * v * (v + n * tau**2)))
    assert expsim.always_valid_p(diff, n, v, tau) == pytest.approx(min(1, 1 / lam))
    assert expsim.always_valid_p(0.0, n, v, tau) == pytest.approx(1.0)
    rng = np.random.default_rng(2)
    y, arm = rng.normal(0, 1, 6_000), np.r_[np.zeros(3_000), np.ones(3_000)].astype(int)
    p = expsim.msprt(y, arm, tau=0.1, sigma2=1.0)
    m = y[arm == 1].mean() - y[arm == 0].mean()
    assert p == pytest.approx(expsim.always_valid_p(m, 3_000, 2.0, 0.1))
    walks = rng.normal(0, 1, (2_000, 50)).cumsum(axis=1)  # A/A pair differences, v = 1
    n = np.arange(1, 51)
    stopped = (expsim.always_valid_p(walks / n, n, 1.0, 0.5) < 0.05).any(axis=1)
    assert stopped.mean() < 0.05


def test_bot_filter():
    arm = expsim.assign(T.user, "f")
    keep = expsim.bot_filter(T, arm)
    assert not keep[T.bot].any() and 0.97 < keep[~T.bot].mean() < 1.0
    broken = expsim.bot_filter(T, arm, broken_arm=1)
    assert broken[T.bot & (arm == 1)].all() and not broken[T.bot & (arm == 0)].any()
