"""Every number printed in the answers to Book 20, chapter 27 (Experiments and Causal Reasoning): sample sizes and
allocations, a sample-ratio test, two looks and a Pocock-style boundary, weekly cycles, ratio metrics, covariate and
stratified adjustment, interference, survivorship, an encouragement design, propensity weights, a mediator, a cut-off,
baseline adjustment, a noisy proxy, unequal costs, a small mismatch, triggering, and weighting estimators simulated
against a known truth."""

import math

import numpy as np
from scipy import optimize, stats
from scipy.stats import multivariate_normal

NONNUMERIC = {}
K = (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) ** 2
RHO = math.sqrt(0.5)
COV = [[1, RHO], [RHO, 1]]


def n_two_props(p1, p2):
    return K * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2


def test_q1():
    assert round(K, 2) == 7.85 and round(stats.norm.ppf(0.8), 3) == 0.842
    a, b = n_two_props(0.05, 0.055), n_two_props(0.05, 0.0525)
    assert round(a, -2) == 31_200 and round(16 * 0.05 * 0.95 / 0.005**2) == 30_400 and round(b, -3) == 122_000
    assert round(0.055 * 0.945, 4) == 0.0520 and round(b / a, 1) == 3.9
    assert round(a / 5000, 1) == 6.2 and round(b / 5000, 1) == 24.4 and math.ceil(b / 5000 / 7) == 4


def chi2_split(a, b):
    m = (a + b) / 2
    c = ((a - m) ** 2 + (b - m) ** 2) / m
    return c, stats.chi2.sf(c, 1)


def test_q2():
    c, p = chi2_split(50_500, 49_500)
    assert c == 10.0 and round(p, 4) == 0.0016 and round(1000 / math.sqrt(100_000), 2) == 3.16
    c, p = chi2_split(5050, 4950)
    assert c == 1.0 and round(p, 2) == 0.32


def test_q3():
    v50, v90 = 2 / 50_000, 1 / 90_000 + 1 / 10_000
    assert round(v90 / v50, 2) == 2.78 and round(math.sqrt(v90 / v50), 2) == 1.67
    assert round(0.25 / 0.09, 2) == 2.78 and round(100_000 * v90 / v50, -3) == 278_000


def test_q4():
    assert round(820 / 1100, 3) == 0.745 and round(335 / 1100, 3) == 0.305
    assert (800 / 1000, 20 / 100, 85 / 100, 250 / 1000) == (0.8, 0.2, 0.85, 0.25)
    assert round(1000 / 1100, 2) == 0.91
    for w in (0.1, 0.5, 0.9):
        assert abs((w * 0.85 + (1 - w) * 0.25) - (w * 0.8 + (1 - w) * 0.2) - 0.05) < 1e-12


def test_q5():
    s = optimize.brentq(lambda s: 5 * s + 25 * (1 - s) - 9, 0, 1)
    t = optimize.brentq(lambda s: 5 * s + 25 * (1 - s) - 21, 0, 1)
    assert round(s, 6) == 0.8 and round(t, 6) == 0.2


def test_q6():
    assert (130 - 100) - (96 - 80) == 14 and round(130 - 100 * 96 / 80, 6) == 10
    assert round(130 / 120 - 1, 3) == 0.083


def test_q7():
    assert 100 + 0.5 * (80 - 100) == 90
    rng = np.random.default_rng(0)
    level = rng.normal(100, math.sqrt(50), 400_000)
    m1 = level + rng.normal(0, math.sqrt(50), level.size)
    m2 = level + rng.normal(0, math.sqrt(50), level.size)
    sel = np.abs(m1 - 80) < 1
    assert abs(m2[sel].mean() - 90) < 0.5


def two_looks(c, mean=(0, 0)):
    d = multivariate_normal(mean=list(mean), cov=COV)
    return 1 - (d.cdf([c, c]) - d.cdf([c, -c]) - d.cdf([-c, c]) + d.cdf([-c, -c]))


def pocock():
    return optimize.brentq(lambda c: two_looks(c) - 0.05, 1.9, 2.5)


def test_q8():
    assert round(two_looks(1.96), 3) == 0.083 and round(1 - 0.95**2, 4) == 0.0975
    c = pocock()
    assert round(c, 3) == 2.178 and round(2 * stats.norm.sf(c), 3) == 0.029 and round(0.083 / 0.05, 2) == 1.66


def test_q9():
    assert (5 * 2 + 3 * -1) / 8 == 0.875


def test_q10():
    light_v, heavy_v = 0.9 * 1, 0.1 * 100
    tot = (0.9 * 0.5 + 0.1 * 5) / (light_v + heavy_v)
    mr = 0.9 * 0.5 + 0.1 * 0.05
    assert round(tot, 4) == 0.0872 and mr == 0.455 and round(95 / 1090, 4) == 0.0872
    l_tot, l_mr = (0.9 * 0.55 + 0.5) / 10.9, 0.9 * 0.55 + 0.1 * 0.05
    h_tot, h_mr = (0.45 + 0.1 * 5.5) / 10.9, 0.45 + 0.1 * 0.055
    assert round(100 * (l_tot / tot - 1), 1) == 4.7 and round(100 * (l_mr / mr - 1), 1) == 9.9
    assert round(100 * (h_tot / tot - 1), 1) == 5.3 and round(100 * (h_mr / mr - 1), 1) == 0.1
    assert round(l_mr, 6) == 0.5 and round(h_mr, 4) == 0.4555


def test_q11():
    assert round(1 - 0.7**2, 2) == 0.51 and round(1 - 0.3**2, 2) == 0.91
    rng = np.random.default_rng(0)
    n = 200_000
    t = rng.integers(0, 2, n)
    x = rng.normal(size=n) + t
    y = x + rng.normal(size=n)
    theta = np.cov(x, y)[0, 1] / x.var(ddof=1)
    adj = y - theta * (x - x.mean())
    assert abs(theta - 1) < 0.01 and abs(adj[t == 1].mean() - adj[t == 0].mean()) < 0.02
    assert abs(y[t == 1].mean() - y[t == 0].mean() - 1) < 0.02
    # a pre-period covariate with correlation 0.7 cuts the variance to 0.51
    pre = rng.normal(size=n)
    yy = 0.7 * pre + math.sqrt(1 - 0.49) * rng.normal(size=n)
    th = np.cov(pre, yy)[0, 1] / pre.var(ddof=1)
    assert abs((yy - th * pre).var() / yy.var() - 0.51) < 0.01


def test_q12():
    assert 9 + 0.25 * (8 - 2) ** 2 == 18
    rng = np.random.default_rng(0)
    reps, n = 4000, 400
    naive, strat = [], []
    for _ in range(reps):
        g = rng.integers(0, 2, n)
        t = rng.integers(0, 2, n)
        y = np.where(g == 1, 8.0, 2.0) + 3 * rng.normal(size=n)
        naive.append(y[t == 1].mean() - y[t == 0].mean())
        est = [y[(t == 1) & (g == k)].mean() - y[(t == 0) & (g == k)].mean() for k in (0, 1)]
        strat.append(0.5 * est[0] + 0.5 * est[1])
    assert abs(np.var(strat) / np.var(naive) - 0.5) < 0.05


def test_q13():
    demand_c, demand_t, supply = 50, 75, 100
    share = supply / (demand_c + demand_t)
    assert share == 0.8 and demand_t * share == 60 and demand_c * share == 40 and 60 / 40 - 1 == 0.5
    assert min(supply, 200 * 0.5) == min(supply, 200 * 0.75) == 100
    assert min(1000, 200 * 0.75) / min(1000, 200 * 0.5) - 1 == 0.5
    sales = [sum(min(k, 100) * stats.binom.pmf(k, 200, q) for k in range(201)) for q in (0.5, 0.75)]
    assert round(sales[0], 1) == 97.2 and round(sales[1], 1) == 100.0 and round(100 * (sales[1] / sales[0] - 1)) == 3


def test_q14():
    assert (2 + 10) / 2 == 6 and round(6 / 5 - 1, 6) == 0.2 and round(0.8 * 6, 6) == 4.8
    assert round(4.8 / 5 - 1, 6) == -0.04


def test_q15():
    itt, first = 10.6 - 10.0, 0.5 - 0.2
    assert round(itt, 6) == 0.6 and round(itt / first, 6) == 2.0 and round((itt - 0.15) / first, 6) == 1.5
    assert round(0.15 / first, 6) == 0.5


def test_q16():
    treated = (0.5 * 0.8 * 10 + 0.5 * 0.2 * 4) / 0.5
    control = (0.5 * 0.2 * 8 + 0.5 * 0.8 * 3) / 0.5
    assert round(treated, 6) == 8.8 and round(control, 6) == 4.0 and round(treated - control, 6) == 4.8
    ipw1 = 0.5 * 0.8 * 10 / 0.8 + 0.5 * 0.2 * 4 / 0.2
    ipw0 = 0.5 * 0.2 * 8 / 0.2 + 0.5 * 0.8 * 3 / 0.8
    assert round(ipw1, 6) == 7 and round(ipw0, 6) == 5.5 and round(ipw1 - ipw0, 6) == 1.5
    assert round(0.8 * 2 + 0.2 * 1, 6) == 1.8


def test_q17():
    old_buy, new_buy = 0.5 * 0.10, 0.5 * 0.10 + 0.1 * 0.10
    assert round(old_buy, 6) == 0.05 and round(new_buy, 6) == 0.06 and round(new_buy / 0.2, 6) == 0.3


def test_q18():
    def y(s):
        return 10 + 0.05 * (s - 700) + 2 * (s >= 700)

    s = np.linspace(600, 800, 200_001)
    out = y(s)
    above, below = out[s >= 700].mean(), out[s < 700].mean()
    assert round(above - below, 2) == 7.0 and round(above, 1) == 14.5 and round(below, 1) == 7.5
    near = np.abs(s - 700) <= 10
    assert round(out[near & (s >= 700)].mean() - out[near & (s < 700)].mean(), 2) == 2.5
    rng = np.random.default_rng(0)
    ss = rng.uniform(600, 800, 20_000)
    yy = y(ss) + rng.normal(size=ss.size)
    hi, lo = ss >= 700, ss < 700
    b_hi = np.polyfit(ss[hi] - 700, yy[hi], 1)
    b_lo = np.polyfit(ss[lo] - 700, yy[lo], 1)
    assert abs(b_hi[1] - b_lo[1] - 2) < 0.1


def test_q19():
    c = pocock()
    d = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    assert round(d, 2) == 2.80 and round(d / math.sqrt(2), 2) == 1.98

    def power(drift):
        return 1 - multivariate_normal(mean=[drift / math.sqrt(2), drift], cov=COV).cdf([c, c])

    assert round(power(d), 3) == 0.756
    dd = optimize.brentq(lambda x: power(x) - 0.8, 2, 4)
    infl = (dd / d) ** 2
    assert round(dd, 2) == 2.95 and round(infl, 2) == 1.11
    stop1 = stats.norm.sf(c - dd / math.sqrt(2))
    assert round(stop1, 2) == 0.46 and round(infl * (1 - 0.5 * stop1), 3) == 0.853
    stop0 = 2 * stats.norm.sf(c)
    assert round(stop0, 3) == 0.029 and round(infl * (1 - 0.5 * stop0), 3) == 1.094


def test_q20():
    # within-group regression of later on earlier, slope 0.5, means stable
    a_int, b_int = 60 - 0.5 * 60, 40 - 0.5 * 40
    assert (a_int, b_int) == (30, 20) and b_int - a_int == -10
    rng = np.random.default_rng(0)
    n = 100_000
    g = rng.integers(0, 2, n)
    mu = np.where(g == 1, 40.0, 60.0)
    x = mu + 10 * rng.normal(size=n)
    y = mu + 0.5 * (x - mu) + math.sqrt(75) * rng.normal(size=n)
    change = (y - x)[g == 1].mean() - (y - x)[g == 0].mean()
    coef = np.linalg.lstsq(np.column_stack([np.ones(n), x, g]), y, rcond=None)[0]
    assert abs(change) < 0.2 and abs(coef[2] + 10) < 0.2 and abs(coef[1] - 0.5) < 0.01


def test_q21():
    assert 2 / 2 == 1
    b = np.linalg.solve([[2, 1], [1, 2]], [2, 1.5])
    assert [round(v, 3) for v in b] == [0.833, 0.333] and round((b[0] - 0.5) / 0.5, 3) == 0.667
    rng = np.random.default_rng(0)
    n = 400_000
    u, eta, eps, nu = rng.normal(size=(4, n))
    t = u + eta
    y = 0.5 * t + u + eps
    w = u + nu
    naive = np.polyfit(t, y, 1)[0]
    exact = np.linalg.lstsq(np.column_stack([np.ones(n), t, u]), y, rcond=None)[0][1]
    proxy = np.linalg.lstsq(np.column_stack([np.ones(n), t, w]), y, rcond=None)[0][1]
    assert abs(naive - 1) < 0.01 and abs(exact - 0.5) < 0.01 and abs(proxy - 5 / 6) < 0.01


def test_q22():
    def var(n1, n2):
        return 1 / n1 + 1 / n2

    budget = 600.0
    res = optimize.minimize_scalar(lambda n2: var(budget - 4 * n2, n2), bounds=(1, budget / 4 - 1), method="bounded")
    n2 = res.x
    assert abs((budget - 4 * n2) / n2 - 2) < 1e-3
    best, even = var(budget / 3, budget / 6) * budget, var(budget / 5, budget / 5) * budget
    assert round(best, 6) == 9 and round(even, 6) == 10
    best100, even100 = var(budget * 10 / 110, budget / 110) * budget, 2 * 101
    assert round(best100, 6) == 121 and round(1 - best100 / even100, 2) == 0.40


def test_q23():
    assert round(0.0025 * 1e5 / math.sqrt(0.9975e5), 2) == 0.79 and round(math.sqrt(0.9975e5)) == 316
    zc = stats.norm.ppf(1 - 0.0005)
    n = (zc * math.sqrt(0.9975) / 0.0025) ** 2
    assert round(zc, 2) == 3.29 and round(n / 1e6, 2) == 1.73
    assert round(100 * (1 / 0.995 - 1), 2) == 0.50
    # at that size, the split test rejects at 0.001 about half the time
    rng = np.random.default_rng(0)
    kept = rng.binomial(int(n) // 2, 0.995, 4000)
    ctrl = np.full(4000, int(n) // 2)
    z = (ctrl - kept) / np.sqrt(ctrl + kept)
    assert abs((np.abs(z) > zc).mean() - 0.5) < 0.03


def test_q24():
    nt = n_two_props(0.2, 0.21)
    assert round(nt, -2) == 25_600 and round(10 * nt, -3) == 256_000
    pa = 0.1 * 0.2 + 0.9 * 0.05
    na = n_two_props(pa, pa + 0.001)
    assert round(pa, 6) == 0.065 and round(na, -3) == 961_000 and round(na / (10 * nt), 1) == 3.8


def estimates(seed, n=20_000):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    e = 1 / (1 + np.exp(-2 * x))
    t = (rng.random(n) < e).astype(float)
    y = t + np.exp(x) + rng.standard_normal(n)
    naive = y[t == 1].mean() - y[t == 0].mean()
    ols = np.linalg.lstsq(np.column_stack([np.ones(n), t, x]), y, rcond=None)[0][1]
    w1, w0 = t / e, (1 - t) / (1 - e)
    hajek = (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum()
    ec = np.clip(e, 0.05, 0.95)
    c1, c0 = t / ec, (1 - t) / (1 - ec)
    clip = (c1 * y).sum() / c1.sum() - (c0 * y).sum() / c0.sum()

    def aipw(feature):
        m = []
        for arm in (1, 0):
            mask = t == arm
            coef = np.linalg.lstsq(np.column_stack([np.ones(mask.sum()), feature[mask]]), y[mask], rcond=None)[0]
            m.append(coef[0] + coef[1] * feature)
        m1, m0 = m
        return (m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)).mean()

    ess = w1.sum() ** 2 / (w1**2).sum()
    return naive, ols, hajek, clip, aipw(x), aipw(np.exp(x)), ess, t.sum(), w1.max()


def test_q25():
    r = np.array([estimates(s) for s in range(2000)])
    means, med = r.mean(0), np.median(r, 0)
    lo, hi = np.percentile(r, 5, 0), np.percentile(r, 95, 0)
    assert [round(v, 2) for v in med[:6]] == [2.82, 0.71, 1.06, 1.34, 1.04, 1.00]
    assert [round(v, 2) for v in lo[:6]] == [2.76, 0.66, 0.66, 1.25, 0.69, 0.95]
    assert [round(v, 2) for v in hi[:6]] == [2.87, 0.77, 1.23, 1.41, 1.27, 1.05]
    assert round(means[2], 2) == 1.00 and round(means[4], 2) == 1.00 and round(r[:, 2].min()) == -9
    blocks = r[:, 2].reshape(10, 200).std(1)
    assert round(r[:, 2].std(), 2) == 0.35 and round(blocks.min(), 2) == 0.13 and round(blocks.max(), 2) == 0.74
    assert round(means[3] - 1, 2) == 0.33
    assert round(means[6], -2) == 2800 and round(np.median(r[:, 6]), -2) == 3000 and round(means[7], -3) == 10_000
    assert np.median(r[:, 8]) > 100
