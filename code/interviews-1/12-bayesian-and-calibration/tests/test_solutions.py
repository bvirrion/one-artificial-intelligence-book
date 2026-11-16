"""Every number printed in the answers to Book 20, chapter 12 (Bayesian Methods and Calibration)."""

import math
from math import comb

import numpy as np
from scipy import integrate, optimize, special, stats

NONNUMERIC = {}


def sig(z):
    return 1 / (1 + math.exp(-z))


def h2(q):
    return -(q * math.log2(q) + (1 - q) * math.log2(1 - q))


def test_q1():
    b = stats.beta(2 + 7, 2 + 3)
    assert math.isclose(b.mean(), 9 / 14) and round(9 / 14, 3) == 0.643 and round(8 / 12, 3) == 0.667
    grid = np.linspace(0.001, 0.999, 99_801)
    assert abs(grid[np.argmax(b.pdf(grid))] - 8 / 12) < 1e-4
    assert round(b.std(), 3) == 0.124
    assert abs(grid[np.argmax(stats.beta(8, 4).pdf(grid))] - 0.7) < 1e-4


def test_q2():
    prec = 1 + 4
    assert (4 * 2) / prec == 1.6 and 1 / prec == 0.2
    assert round(200 / 101, 2) == 1.98
    assert 1 / 0.25 == 4


def test_q3():
    g = stats.gamma(12, scale=1 / 5)
    lo, hi = g.interval(0.95)
    assert math.isclose(g.mean(), 2.4) and math.isclose(g.var(), 0.48)
    assert round(lo, 2) == 1.24 and round(hi, 2) == 3.94 and round(g.std(), 2) == 0.69
    assert 12 / 6 == 2


def test_q4():
    w, c, a = np.array([0.5, 0.3, 0.2]), np.array([0.9, 0.7, 0.5]), np.array([0.75, 0.65, 0.55])
    assert math.isclose((w * np.abs(c - a)).sum(), 0.1)
    assert math.isclose((w * (c - a)).sum(), 0.08)
    assert round(np.abs(c - a).mean(), 3) == 0.083
    assert math.isclose(w[0] * 0.15 / 0.1, 0.75)


def test_q5():
    f, y = np.array([0.9, 0.6, 0.7]), np.array([1, 0, 1])
    assert round(((f - y) ** 2).mean(), 3) == 0.153
    assert round(-np.mean(y * np.log(f) + (1 - y) * np.log(1 - f)), 3) == 0.459
    c = 2 / 3
    assert round(((c - y) ** 2).mean(), 3) == 0.222
    assert round(-np.mean(y * math.log(c) + (1 - y) * math.log(1 - c)), 3) == 0.637


def test_q6():
    assert round(sig(3), 3) == 0.953 and round(sig(1.5), 3) == 0.818 and round(sig(6), 3) == 0.998
    r = np.random.default_rng(0)
    z = r.standard_normal((1000, 5))
    for t in (0.5, 2.0, 7.0):
        assert (np.argmax(z / t, 1) == np.argmax(z, 1)).all()


def test_q7():
    b = stats.beta(2, 10)
    assert round(b.mean(), 3) == 0.167 and round(b.median(), 3) == 0.148
    assert round((2 - 1 / 3) / (12 - 2 / 3), 3) == 0.147
    lo, hi = b.interval(0.9)
    assert round(lo, 2) == 0.03 and round(hi, 2) == 0.36
    s = b.rvs(400_000, random_state=1)
    cs = np.linspace(0.05, 0.3, 251)
    assert abs(cs[np.argmin([np.mean((s - c) ** 2) for c in cs])] - b.mean()) < 0.002
    assert abs(cs[np.argmin([np.mean(np.abs(s - c)) for c in cs])] - b.median()) < 0.003


def test_q8():
    e2 = 9 * 10 / (14 * 15)
    assert math.isclose(e2, 3 / 7) and round(e2, 3) == 0.429 and round((9 / 14) ** 2, 3) == 0.413
    assert math.isclose(e2 - (9 / 14) ** 2, stats.beta(9, 5).var()) and round(stats.beta(9, 5).var(), 4) == 0.0153
    assert math.isclose(9 / 14 * 10 / 15, e2)
    e10 = special.beta(19, 5) / special.beta(9, 5)
    assert round(e10, 3) == 0.038 and round((9 / 14) ** 10, 3) == 0.012 and e10 / (9 / 14) ** 10 > 3


def test_q9():
    x, y = np.array([-1, -1, 1, 1, 1.0]), np.array([-0.9, -1.2, 1.1, 0.8, 1.2])
    prec = 1 + (x**2).sum() / 0.25
    mean = (x @ y / 0.25) / prec
    assert prec == 21 and round(1 / prec, 4) == 0.0476 and round(mean, 3) == 0.990
    for xn, m, v, share in [(3, 2.97, 0.679, 0.37), (10, 9.90, 5.01, 0.05)]:
        var = 0.25 + xn**2 / prec
        assert round(xn * mean, 2) == m and round(var, 3 if xn == 3 else 2) == v and round(0.25 / var, 2) == share
    assert round(0.25 + 100 / 2001, 2) == 0.30


def test_q10():
    k = lambda a, b, ell=1.0: math.exp(-((a - b) ** 2) / (2 * ell**2))  # noqa: E731
    out = {x: (k(x, 0) / 1.01, 1 - k(x, 0) ** 2 / 1.01) for x in (0, 1, 3)}
    assert round(out[0][0], 3) == 0.990 and round(out[0][1], 4) == 0.0099
    assert round(out[1][0], 3) == 0.601 and round(out[1][1], 3) == 0.636
    assert round(out[3][0], 3) == 0.011 and round(out[3][1], 4) == 0.9999
    assert round(k(1, 0), 3) == 0.607 and round(k(3, 0), 4) == 0.0111
    assert round(k(1, 0, 2.0), 3) == 0.882 and round(1 - k(1, 0, 2.0) ** 2 / 1.01, 2) == 0.23


def test_q11():
    p = [0.9, 0.1, 0.9, 0.1, 0.9]
    tot, ale = h2(np.mean(p)), np.mean([h2(q) for q in p])
    assert round(np.mean(p), 2) == 0.58 and round(tot, 3) == 0.981 and round(ale, 3) == 0.469 and round(tot - ale, 3) == 0.512
    assert math.isclose(h2(0.58) - h2(0.58), 0)
    assert h2(0.5) == 1


def test_q12():
    assert round(sig(1), 3) == 0.731 and round(sig(10), 5) == 0.99995 and round(1 - sig(10), 6) == 0.000045


def test_q13():
    c, a = np.array([0.6, 0.7, 0.8, 0.9]), np.array([0.62, 0.66, 0.70, 0.74])
    assert np.allclose(a - c, [0.02, -0.04, -0.10, -0.16]) and math.isclose(np.abs(a - c).mean(), 0.08)
    slope, icpt = np.polyfit(c, a, 1)
    assert math.isclose(slope, 0.4) and round(icpt / (1 - slope), 2) == 0.63


def test_q14():
    prec = 100 + 4
    assert round(8 / prec, 3) == 0.077 and round(1 / math.sqrt(prec), 3) == 0.098
    z = 2 / math.sqrt(0.26)
    assert round(z, 2) == 3.92 and round(2 * stats.norm.sf(z) * 1e5) == 9
    assert (100 * 2) / (100 + 100) == 1


def test_q15():
    a, b = stats.beta(41, 161), stats.beta(56, 146)
    p = integrate.quad(lambda x: a.pdf(x) * b.sf(x), 0, 1, limit=200)[0]
    assert round(p, 4) == 0.9605
    r = np.random.default_rng(0)
    assert abs((b.rvs(2_000_000, random_state=r) > a.rvs(2_000_000, random_state=r)).mean() - p) < 0.001
    sd = math.sqrt(a.var() + b.var())
    assert round(a.mean(), 3) == 0.203 and round(b.mean(), 3) == 0.277 and round(sd, 3) == 0.042
    assert round(stats.norm.cdf((b.mean() - a.mean()) / sd), 3) == 0.961
    se = math.sqrt(0.2375 * 0.7625 * 2 / 200)
    z = 0.075 / se
    assert round(se, 4) == 0.0426 and round(z, 2) == 1.76 and round(stats.norm.sf(z), 3) == 0.039
    lo, hi = stats.norm(b.mean() - a.mean(), sd).interval(0.95)
    assert round(lo, 2) == -0.01 and round(hi, 2) == 0.16


def test_q16():
    fair = comb(10, 7) / 1024
    unif = integrate.quad(lambda q: stats.binom.pmf(7, 10, q), 0, 1)[0]
    assert math.isclose(unif, 1 / 11, rel_tol=1e-9) and round(fair, 3) == 0.117 and round(unif, 3) == 0.091
    bf = fair / unif
    assert round(bf, 2) == 1.29 and round(bf / (1 + bf), 2) == 0.56
    assert round(10 / 1024, 4) == 0.0098 and round(10 / 1024 * 11, 3) == 0.107 and round(1 / (10 / 1024 * 11)) == 9
    assert round(comb(10, 5) / 1024, 3) == 0.246 and round(comb(10, 5) / 1024 * 11, 1) == 2.7
    narrow = integrate.quad(lambda q: stats.binom.pmf(7, 10, q), 0.4, 0.6)[0] / 0.2
    assert round(fair / narrow, 2) == 0.97


def test_q17():
    th = np.linspace(-3, 3, 600_001)
    p = 1 / (1 + np.exp(-th))
    dens = stats.beta(9, 5).pdf(p) * p * (1 - p)
    mode = th[np.argmax(dens)]
    assert abs(mode - math.log(9 / 5)) < 1e-4 and round(math.log(9 / 5), 3) == 0.588 and round(9 / 14, 3) == 0.643
    et = special.digamma(9) - special.digamma(5)
    assert math.isclose(et, 1 / 5 + 1 / 6 + 1 / 7 + 1 / 8) and round(et, 3) == 0.635 and round(sig(et), 3) == 0.654
    s = stats.beta(9, 5).rvs(1_000_000, random_state=2)
    assert abs(np.log(s / (1 - s)).mean() - et) < 0.003
    assert abs(np.median(np.log(s / (1 - s))) - special.logit(stats.beta(9, 5).median())) < 0.003
    assert round(math.log(2), 3) == 0.693


def test_q18():
    n, m = 20_000, 500
    assert n * n * 8 / 1e9 == 3.2 and round(n**3 / 3 / 1e12, 1) == 2.7 and round(n**3 / 3 / 1e11) == 27
    assert n * m * m == 5e9 and n * m * 8 / 1e6 == 80 and m * m * 8 / 1e6 == 2
    assert round(n**3 / 3 / (n * m * m)) == 533 and n * n == 4e8


def test_q19():
    r = np.random.default_rng(12)
    n = 20_000
    zt = r.normal(0, 1.5, n)
    y = r.random(n) < 1 / (1 + np.exp(-zt))
    zm = 3 * zt
    fit, te = np.arange(n) < n // 2, np.arange(n) >= n // 2

    def nll(t, idx, z=zm):
        s = z[idx] / t
        return np.mean(np.logaddexp(0, s) - y[idx] * s)

    def ece(z, yy, bins=15):
        p = 1 / (1 + np.exp(-z))
        conf = np.maximum(p, 1 - p)
        acc = (p > 0.5) == yy
        b = np.minimum(np.floor(conf * bins), bins - 1).astype(int)
        return sum((b == k).mean() * abs(conf[b == k].mean() - acc[b == k].mean()) for k in range(bins) if (b == k).any())

    t = optimize.minimize_scalar(lambda t: nll(t, fit), bounds=(0.1, 10), method="bounded").x
    assert round(t, 2) == 2.99 and abs(t - 3) < 0.01
    assert round(ece(zm[te], y[te]), 3) == 0.144 and round(ece(zm[te] / t, y[te]), 3) == 0.007
    assert round(ece(zt[te], y[te]), 3) == 0.008
    assert round(nll(1, te), 3) == 0.717 and round(nll(t, te), 3) == 0.519
    assert round(((zm[te] > 0) == y[te]).mean(), 3) == 0.742 == round(((zm[te] / t > 0) == y[te]).mean(), 3)


def test_q20():
    def brier(groups):
        tot = sum(w * ((f - o) ** 2 + o * (1 - o)) for w, f, o in groups)
        obar = sum(w * o for w, _, o in groups)
        rel = sum(w * (f - o) ** 2 for w, f, o in groups)
        res = sum(w * (o - obar) ** 2 for w, _, o in groups)
        assert math.isclose(tot, rel - res + obar * (1 - obar))
        return tot, rel, res

    assert np.allclose(brier([(1, 0.3, 0.3)]), (0.21, 0, 0))
    assert np.allclose(brier([(0.5, 0.1, 0.1), (0.5, 0.5, 0.5)]), (0.17, 0, 0.04))
    assert np.allclose(brier([(0.5, 0.2, 0.1), (0.5, 0.4, 0.5)]), (0.18, 0.01, 0.04))
    r = np.random.default_rng(3)
    grp = r.random(400_000) < 0.5
    y = r.random(grp.size) < np.where(grp, 0.1, 0.5)
    f = np.where(grp, 0.2, 0.4)
    assert abs(((f - y) ** 2).mean() - 0.18) < 0.002
