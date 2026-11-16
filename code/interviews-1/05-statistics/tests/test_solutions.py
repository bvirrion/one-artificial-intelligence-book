"""Every number printed in the answers to Book 20, chapter 5 (Statistics): exact values, then seeded simulations."""

import itertools
import math
from fractions import Fraction as F

import numpy as np
import pytest
from scipy import stats

NONNUMERIC = {}


def rng(seed=0):
    return np.random.default_rng(seed)


def test_q1():
    assert 2 / math.sqrt(400) == 0.1 and 2 / math.sqrt(1600) == 0.05
    x = rng(1).normal(0, 2, (20_000, 400)).mean(axis=1)
    assert abs(x.std() - 0.1) < 0.002
    assert round(1.96 * 0.1, 1) == 0.2


def test_q2():
    ll = lambda p: 7 * math.log(p) + 13 * math.log(1 - p)  # noqa: E731
    grid = np.linspace(0.01, 0.99, 9801)
    assert math.isclose(grid[np.argmax([ll(p) for p in grid])], 0.35)
    se = math.sqrt(0.35 * 0.65 / 20)
    assert round(se, 3) == 0.107 and round(1.96 * se, 2) == 0.21
    assert round(0.35 - 1.96 * se, 2) == 0.14 and round(0.35 + 1.96 * se, 2) == 0.56
    h = 1e-5
    curv = (ll(0.35 + h) - 2 * ll(0.35) + ll(0.35 - h)) / h**2
    assert math.isclose(-1 / curv, 0.35 * 0.65 / 20, rel_tol=1e-4)
    se_diff = math.sqrt(0.35 * 0.65 / 20 + 0.4 * 0.6 / 20)
    assert round(se_diff, 2) == 0.15 and round(math.sqrt(0.4 * 0.6 / 20), 3) == 0.110 and 0.3 < 0.05 / se_diff < 0.36


def test_q3():
    x = np.array([100] * 99 + [10_000])
    assert x.mean() == 199 and np.median(x) == 100
    assert np.median(np.array([100] * 99 + [10**6])) == 100


def test_q4():
    z = stats.norm.isf(0.015)
    assert round(stats.norm.cdf(z - 1.96), 2) == 0.58
    # with a low prior of a real effect, p = 0.03 can leave the null more likely
    r = rng(2)
    n, prior = 200_000, 0.1
    real = r.random(n) < prior
    zs = r.standard_normal(n) + np.where(real, 1.0, 0.0)
    near = np.abs(2 * stats.norm.sf(np.abs(zs)) - 0.03) < 0.005
    assert (~real[near]).mean() > 0.5


def test_q5():
    assert F(1, 12) * 12 == 1
    s = rng(3).random((10**6, 12)).sum(axis=1) - 6
    assert abs(s.mean()) < 0.003 and abs(s.var() - 1) < 0.005
    assert abs(s).max() < 6
    assert round(2 * stats.norm.sf(6) * 1e9, 1) == 2.0
    assert math.isclose(stats.kurtosis(s), -0.1, abs_tol=0.01) and math.isclose(-1.2 / 12, -0.1)
    # heavier shoulders near one sd, thinner tails beyond two
    assert (np.abs(s) > 1).mean() > 2 * stats.norm.sf(1) and (np.abs(s) > 2.5).mean() < 2 * stats.norm.sf(2.5)


def test_q6():
    assert math.isclose(40 * 0.05, 2) and round(1 - 0.95**40, 2) == 0.87 and round(0.95**40, 3) == 0.129
    assert 0.05 / 40 == 0.00125 and round(1 - 0.95 ** (1 / 40), 5) == 0.00128
    hits = (rng(4).random((50_000, 40)) < 0.05).sum(axis=1)
    assert abs(hits.mean() - 2) < 0.02 and abs((hits > 0).mean() - 0.871) < 0.005


def test_q7():
    z95, z99 = stats.norm.isf(0.025), stats.norm.isf(0.005)
    assert round(z95, 3) == 1.960 and round(z99, 3) == 2.576
    assert round(z99 / z95, 2) == 1.31 and round((z99 / z95) ** 2, 2) == 1.73
    assert round(stats.norm.isf(0.05), 3) == 1.645
    z999 = stats.norm.isf(0.0005)
    assert round(z999, 2) == 3.29 and round(z999 / z95, 2) == 1.68 and round((z999 / z95) ** 2, 1) == 2.8


def test_q8():
    a, b = 0.7**7 * 0.3**3, 0.5**10
    assert round(a / b, 2) == 2.28 and round(a * 1e3, 2) == 2.22 and round(b * 1e4, 2) == 9.77
    assert math.isclose(stats.binom.pmf(7, 10, 0.7) / stats.binom.pmf(7, 10, 0.5), a / b)
    assert round(math.log(a / b), 2) == 0.82 and round(10 * math.log(100) / math.log(a / b)) == 56


def test_q9():
    assert math.isclose(9.2 * 11 / 10, 10.12)
    r = rng(5)
    m = (r.random((200_000, 10)) * 7.0).max(axis=1)
    assert abs(m.mean() - 7.0 * 10 / 11) < 0.01
    assert abs((11 / 10 * m).mean() - 7.0) < 0.01
    x = r.random((200_000, 10)) * 7.0
    v_mean = (2 * x.mean(axis=1)).var()
    v_max = (11 / 10 * x.max(axis=1)).var()
    assert abs(v_mean - 49 / 30) < 0.03 and abs(v_max - 49 / 120) < 0.01


def test_q10():
    se1, se2 = math.sqrt(0.8 * 0.2 / 1000), math.sqrt(0.835 * 0.165 / 1000)
    assert round(se1 * 100, 2) == 1.26 and round(se2 * 100, 2) == 1.17
    assert round(1.96 * se1 * 100, 1) == 2.5 and round(1.96 * se2 * 100, 1) == 2.3
    assert round((0.8 - 1.96 * se1) * 100, 1) == 77.5 and round((0.835 - 1.96 * se2) * 100, 1) == 81.2
    sed = math.hypot(se1, se2)
    assert round(sed * 100, 2) == 1.73 and round(0.035 / sed, 2) == 2.03
    assert round(2 * stats.norm.sf(0.035 / sed), 3) == 0.043
    assert round(1.96 * (se1 + se2) * 100, 1) == 4.8 and round(1.96 * sed * 100, 1) == 3.4
    z = 1.96 / math.sqrt(2)
    assert round(1 - 2 * stats.norm.sf(z), 2) == 0.83  # equal intervals of ~84 % touch at p = 0.05


def test_q11():
    t = 0.02 / (0.3 / math.sqrt(900))
    assert math.isclose(t, 2.0) and round(2 * stats.t.sf(2.0, 899), 3) == 0.046
    assert round(2 * stats.norm.sf(2), 4) == 0.0455
    r = rng(6)  # pairing: shared item difficulty cancels
    diff = r.normal(0, 1, 900)
    a = (r.random(900) < stats.norm.cdf(diff + 0.5)).astype(float)
    b = (r.random(900) < stats.norm.cdf(diff + 0.55)).astype(float)
    assert np.var(b - a) < np.var(a) + np.var(b)


def test_q12():
    assert 835 - 820 == 15 and 157 - 142 == 15 and 157 + 142 == 299
    assert round(2 * 0.5**15 * 1e5, 1) == 6.1
    assert stats.binomtest(15, 15).pvalue == pytest.approx(2 * 0.5**15)
    assert round(stats.binomtest(157, 299).pvalue, 2) == 0.42
    assert round(15 / math.sqrt(299), 2) == 0.87


def test_q13():
    z = stats.norm.isf(0.025) + stats.norm.isf(0.2)
    assert round(z * z, 2) == 7.85
    var_p = 0.2 - 0.02**2
    n_p = z * z * var_p / 0.02**2
    assert round(n_p) == 3917
    var_u = 0.7 * 0.3 + 0.72 * 0.28
    assert round(var_u, 3) == 0.412 and round(z * z * var_u / 0.0004) == 8076
    assert round(z * z * 0.21 / 0.0004, -2) == 4100
    assert round(z * z * (0.2 - 0.0001) / 0.0001, -2) == 15_700
    # simulate the paired design at n = 3917: power near 0.8
    r = rng(7)
    hits = 0
    for _ in range(2000):
        u = r.random(3917)
        d = np.where(u < 0.11, 1, np.where(u < 0.20, -1, 0))  # discordant 20 %, mean gain 0.02
        hits += abs(d.mean()) / (d.std(ddof=1) / math.sqrt(d.size)) > 1.96
    assert abs(hits / 2000 - 0.8) < 0.03


def test_q14():
    p = [0.001, 0.008, 0.012, 0.03, 0.2]
    m = len(p)
    assert sum(x <= 0.05 / m for x in p) == 2
    holm = 0
    for k, x in enumerate(sorted(p)):
        if x <= 0.05 / (m - k):
            holm += 1
        else:
            break
    assert holm == 3
    bh = max(k + 1 for k, x in enumerate(sorted(p)) if x <= 0.05 * (k + 1) / m)
    assert bh == 4
    adj = stats.false_discovery_control(p, method="bh")
    assert (adj <= 0.05).sum() == 4
    ps = sorted(p)
    holm_steps = [ps[k] <= 0.05 / (5 - k) for k in range(5)]
    assert holm_steps == [True, True, True, False, False]  # 0.2 fails its 0.05 either way; stopping is not the issue


def test_q15():
    assert 0.8 * 100 + 0.05 * 900 == 125 and round(45 / 125, 2) == 0.36
    assert round(49.5 / (49.5 + 8), 2) == 0.86
    r = rng(8)
    real = np.r_[np.ones(100, bool), np.zeros(900, bool)]
    shares = []
    for _ in range(2000):
        flag = np.where(real, r.random(1000) < 0.8, r.random(1000) < 0.05)
        shares.append((~real[flag]).mean())
    assert abs(np.mean(shares) - 0.36) < 0.01


def test_q16():
    assert round(math.exp(2), 2) == 7.39 and round(math.exp(2) * 0.01, 3) == 0.074
    assert round(0.5 * math.exp(2) * 1e-4, 4) == 0.0004
    assert round(math.exp(1.98), 2) == 7.24 and round(math.exp(2.02), 2) == 7.54
    x = rng(9).normal(2, 0.01, 10**6)
    assert abs(np.exp(x).std() - 0.0739) < 0.0005


def test_q17():
    res = stats.chisquare([430, 280, 190, 100], [400, 300, 200, 100])
    assert round(res.statistic, 2) == 4.08 and round(res.pvalue, 2) == 0.25
    assert round(math.sqrt(1000 * 0.4 * 0.6), 1) == 15.5
    r = rng(10)  # a 0.41 instead of 0.40 is rarely caught at n = 1000, nearly always at 10^6
    bad = [0.41, 0.29, 0.2, 0.1]
    caught = np.mean([stats.chisquare(r.multinomial(1000, bad), [400, 300, 200, 100]).pvalue < 0.05
                      for _ in range(2000)])
    assert caught < 0.15
    assert stats.chisquare(r.multinomial(10**6, bad), np.array([0.4, 0.3, 0.2, 0.1]) * 1e6).pvalue < 1e-6


def test_q18():
    for n, tt, pv in ((30, 1.66, 0.11), (300, 5.43, None)):
        t = 0.3 * math.sqrt(n - 2) / math.sqrt(1 - 0.09)
        assert round(t, 2) == tt
        if pv:
            assert round(2 * stats.t.sf(t, n - 2), 2) == pv
        else:
            assert 1e-8 < 2 * stats.t.sf(t, n - 2) < 1e-6
    z = math.atanh(0.3)
    assert round(z, 2) == 0.31 and round(1.96 / math.sqrt(27), 2) == 0.38
    assert round(math.tanh(z - 1.96 / math.sqrt(27)), 2) == -0.07 and round(math.tanh(z + 1.96 / math.sqrt(27)), 2) == 0.60
    assert round(math.tanh(z - 1.96 / math.sqrt(297)), 2) == 0.19 and round(math.tanh(z + 1.96 / math.sqrt(297)), 2) == 0.40


def test_q19():
    assert F(math.comb(10, 9) + 1, 1024) == F(11, 1024) and round(11 / 1024, 3) == 0.011
    assert round(22 / 1024, 3) == 0.021
    assert math.isclose(stats.binomtest(9, 10).pvalue, 22 / 1024)


def test_q20():
    pe = 0.7**2 + 0.3**2
    assert math.isclose(pe, 0.58) and round((0.85 - pe) / (1 - pe), 2) == 0.64
    pe2 = 0.7 * 0.5 + 0.3 * 0.5
    assert math.isclose(pe2, 0.5) and math.isclose((0.8 - pe2) / (1 - pe2), 0.6)
    from sklearn.metrics import cohen_kappa_score  # noqa: PLC0415
    a = np.r_[np.ones(140), np.zeros(60)]
    b = np.r_[np.ones(125), np.zeros(15), np.ones(15), np.zeros(45)]  # 85 % agreement, both at 70 %
    assert b.mean() == 0.7 and (a == b).mean() == 0.85
    assert round(cohen_kappa_score(a, b), 2) == 0.64


def test_q21():
    assert math.isclose(stats.chi2.sf(6.4, 2), math.exp(-3.2)) and round(math.exp(-3.2), 3) == 0.041
    assert 2 * 3.2 > 2 * 2 and 3.2 < 0.5 * math.log(1000) * 2
    assert round(0.5 * math.log(1000), 2) == 3.45 and round(math.log(1000), 1) == 6.9


def test_q22():
    assert math.comb(6, 3) == 20 and 2 / 20 == 0.1
    assert math.comb(8, 4) == 70 and round(2 / 70, 3) == 0.029
    assert math.comb(10, 5) == 252 and round(2 / 252, 3) == 0.008
    a, b = [1.0, 2.0, 3.0], [10.0, 11.0, 12.0]
    obs = np.mean(b) - np.mean(a)
    allv = a + b
    diffs = []
    for idx in itertools.combinations(range(6), 3):
        g1 = [allv[i] for i in idx]
        g2 = [allv[i] for i in range(6) if i not in idx]
        diffs.append(np.mean(g2) - np.mean(g1))
    assert np.mean(np.abs(diffs) >= abs(obs) - 1e-12) == 0.1


def test_q23():
    k = np.arange(21)
    pk = stats.binom.pmf(k, 20, 0.05)
    ph = k / 20
    se = np.sqrt(ph * (1 - ph) / 20)
    cov = pk[(ph - 1.96 * se <= 0.05) & (0.05 <= ph + 1.96 * se)].sum()
    assert round(cov, 2) == 0.64 and round(cov, 3) == 0.639
    assert round(0.95**20, 3) == 0.358
    wil = [stats.binomtest(int(i), 20).proportion_ci(method="wilson") for i in k]
    cw = sum(pk[i] for i in k if wil[i].low <= 0.05 <= wil[i].high)
    assert round(cw, 2) == 0.92 and round(wil[0].high, 2) == 0.16
    assert 3 / 20 == 0.15


def test_q24():
    assert round(2 / math.sqrt(99), 2) == 0.20
    r = rng(11)
    slopes, slopes2, slopes3 = [], [], []
    for _ in range(4000):
        x = r.standard_normal(100)
        x = (x - x.mean()) / x.std(ddof=1)
        slopes.append(np.polyfit(x, 3 * x + r.normal(0, 2, 100), 1)[0])
        slopes2.append(np.polyfit(2 * x, 6 * x + r.normal(0, 2, 100), 1)[0])
        x3 = np.r_[x, x]
        slopes3.append(np.polyfit(x3, 3 * x3 + r.normal(0, 2, 200), 1)[0])
    assert abs(np.std(slopes) - 2 / math.sqrt(99)) < 0.006
    assert abs(np.std(slopes2) - 1 / math.sqrt(99)) < 0.004
    assert abs(np.std(slopes3) - 2 / math.sqrt(199)) < 0.005


def test_q25():
    assert round(1 / math.sqrt(2 * 49), 3) == 0.101 and round(1 / math.sqrt(8), 3) == 0.354
    s = rng(12).normal(0, 1, (100_000, 50)).std(axis=1, ddof=1)
    assert abs(s.std() - 0.101) < 0.003
    ratio = (0.8 / 0.6) ** 2
    assert round(ratio, 2) == 1.78 and round(2 * stats.f.sf(ratio, 4, 4), 2) == 0.59

    def power(n, r=16 / 9):
        df = n - 1
        return stats.f.sf(stats.f.isf(0.025, df, df) / r, df, df) + stats.f.cdf(stats.f.ppf(0.025, df, df) / r, df, df)

    assert power(90) < 0.8 < power(105)


def test_q26():
    res = stats.kendalltau([1, 2, 3, 4, 5], [2, 1, 3, 5, 4])
    assert math.isclose(res.statistic, 0.6) and round(res.pvalue, 3) == 0.233
    inv = lambda p: sum(p[i] > p[j] for i in range(5) for j in range(i + 1, 5))  # noqa: E731
    counts = np.bincount([inv(p) for p in itertools.permutations(range(5))])
    assert list(counts[:3]) == [1, 4, 9] and counts[:3].sum() == 14 and counts[:2].sum() == 5
    assert round(14 / 120, 3) == 0.117 and round(5 / 120, 2) == 0.04
    d = np.array([1, 1, 0, 1, 1])
    assert 1 - 6 * (d**2).sum() / (5 * 24) == 0.8


def test_q27():
    se = math.sqrt(50 * 50 * 101 / 12) / 2500
    assert round(se, 3) == 0.058 and round(math.sqrt(50 * 50 * 101 / 12), 1) == 145.1
    assert round(0.12 / se, 2) == 2.07 and round(2 * stats.norm.sf(0.12 / se), 3) == 0.039
    r = rng(13)
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415
    y = np.r_[np.ones(50), np.zeros(50)]
    aucs = [roc_auc_score(y, r.random(100)) for _ in range(4000)]
    assert abs(np.std(aucs) - se) < 0.003
    assert abs(np.mean(np.abs(np.array(aucs) - 0.5) >= 0.12) - 0.039) < 0.01
    se400 = math.sqrt(200 * 200 * 401 / 12) / 40_000
    assert abs(se400 / se - 0.5) < 0.01


def test_q28():
    x = np.sort(rng(14).lognormal(4, 0.5, 11))
    meds = np.median(rng(15).choice(x, (20_000, 11)), axis=1)
    assert set(np.unique(meds)) <= set(x)
    assert len(np.unique(meds)) <= 11
    assert F(1 + 11 + 55, 2048) == F(67, 2048) and round(1 - 2 * 67 / 2048, 3) == 0.935
    assert round(1 - 2 * 12 / 2048, 3) == 0.988
    assert math.isclose(1 - 2 * stats.binom.cdf(2, 11, 0.5), 1 - 2 * 67 / 2048)


def test_q29():
    tau2 = 0.0050 - 0.0021
    b = tau2 / (tau2 + 0.0021)
    assert math.isclose(tau2, 0.0029) and round(b, 2) == 0.58
    assert round(0.70 + b * 0.15, 3) == 0.787
    assert round(0.0021 * b, 5) == 0.00122 and round(1 - b, 2) == 0.42
    r = rng(16)  # simulate 50 tasks, raw vs shrunk squared error
    raw, shr = [], []
    for _ in range(2000):
        true = 0.70 + r.normal(0, math.sqrt(tau2), 50)
        obs = true + r.normal(0, math.sqrt(0.0021), 50)
        bhat = max(0.0, 1 - 0.0021 / obs.var(ddof=1))
        est = obs.mean() + bhat * (obs - obs.mean())
        raw.append(np.mean((obs - true) ** 2))
        shr.append(np.mean((est - true) ** 2))
    assert 0.35 < 1 - np.mean(shr) / np.mean(raw) < 0.48
    b = 0.0029 / (0.0029 + 0.85 * 0.15 / 100)
    assert round(0.85 * 0.15 / 100, 4) == 0.0013 and round(b, 2) == 0.69 and round(0.70 + b * 0.15, 2) == 0.80


def test_q30():
    est = 0.7 * 0.95 + 0.3 * 0.60
    assert math.isclose(est, 0.845) and math.isclose(0.5 * 0.95 + 0.5 * 0.60, 0.775)
    v = 0.49 * 0.0475 / 500 + 0.09 * 0.24 / 500
    assert math.isclose(v, 8.975e-5) and round(math.sqrt(v), 4) == 0.0095
    a, b = 0.7 * math.sqrt(0.0475), 0.3 * math.sqrt(0.24)
    assert round(math.sqrt(0.0475), 3) == 0.218 and round(math.sqrt(0.24), 3) == 0.490
    assert round(a, 3) == 0.153 and round(b, 3) == 0.147 and round(1000 * a / (a + b)) == 509
    assert round(math.sqrt(0.49 * 0.0475 / 700 + 0.09 * 0.24 / 300), 4) == 0.0103
    assert round(math.sqrt(0.845 * 0.155 / 1000), 4) == 0.0114
    assert math.isclose(0.6 * 0.95 + 0.4 * 0.6, 0.81)
    r = rng(17)
    ests = [0.7 * (r.random(500) < 0.95).mean() + 0.3 * (r.random(500) < 0.6).mean() for _ in range(20_000)]
    assert abs(np.std(ests) - 0.0095) < 0.0003
