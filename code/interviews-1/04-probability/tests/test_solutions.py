"""Every number printed in the answers to Book 20, chapter 4 (Probability): exact value, then a seeded simulation."""

import itertools
import math
from fractions import Fraction as F

import numpy as np
from scipy import integrate
from scipy.stats import binom, norm, t

NONNUMERIC = {}


def rng(seed=0):
    return np.random.default_rng(seed)


def emax(n):
    """Expected maximum of n independent standard normals."""
    return integrate.quad(lambda x: x * n * norm.pdf(x) * norm.cdf(x) ** (n - 1), -10, 12, limit=200)[0]


def test_q1():
    rolls = list(itertools.product(range(1, 7), repeat=2))
    six = [r for r in rolls if 6 in r]
    assert len(six) == 11
    assert F(sum(sum(r) == 7 for r in six), len(six)) == F(2, 11)
    assert round(2 / 11, 3) == 0.182 and round(1 / 6, 3) == 0.167
    first6 = [r for r in rolls if r[0] == 6]
    assert F(sum(sum(r) == 7 for r in first6), 6) == F(1, 6)


def test_q2():
    prec = lambda pi, tpr=0.9, fpr=0.05: tpr * pi / (tpr * pi + fpr * (1 - pi))  # noqa: E731
    assert round(prec(0.01), 3) == 0.154 and round(0.009 + 0.0495, 4) == 0.0585
    assert math.isclose(prec(0.05 / 0.95), 0.5) and round(0.05 / 0.95 * 100, 1) == 5.3
    assert round(prec(0.01, fpr=0.025), 2) == 0.27 and round(prec(0.01, tpr=1.0), 2) == 0.17
    r = rng(1)
    n = 2_000_000
    pos = r.random(n) < 0.01
    flag = np.where(pos, r.random(n) < 0.9, r.random(n) < 0.05)
    assert abs(pos[flag].mean() - prec(0.01)) < 0.005


def test_q3():
    r = rng(2)
    fixed = [(r.permutation(1000) == np.arange(1000)).sum() for _ in range(20_000)]
    assert abs(np.mean(fixed) - 1) < 0.03
    assert abs(np.mean(np.array(fixed) == 0) - 1 / math.e) < 0.01 and round(1 / math.e, 3) == 0.368
    assert abs(np.var(fixed) - 1) < 0.05
    n = 1000
    assert math.isclose(n * (1 / n) * (1 - 1 / n) + n * (n - 1) * (1 / (n * (n - 1)) - 1 / n**2), 1)


def test_q4():
    assert round(10 * (1 - 0.9**10), 2) == 6.51 and round(0.9**10, 3) == 0.349
    assert round(1 - 1 / math.e, 3) == 0.632
    r = rng(3)
    d = [len(set(r.integers(0, 10, 10))) for _ in range(50_000)]
    assert abs(np.mean(d) - 6.513) < 0.02
    assert round(math.log(10), 1) == 2.3 and math.isclose((1 - 1 / 10**4) ** (10**4 * math.log(10)), 0.1, rel_tol=1e-3)


def test_q5():
    exp = sum(F(6, 6 - k) for k in range(6))
    assert exp == F(147, 10) and 6 * sum(F(1, k) for k in range(1, 7)) == exp
    assert sum(F(1, k) for k in range(1, 7)) == F(49, 20)
    first_four = sum(F(6, 6 - k) for k in range(4))
    assert round(float(first_four), 1) == 5.7 and first_four < 6 and round(float(first_four - 2), 1) == 3.7
    var = sum((1 - F(6 - k, 6)) / F(6 - k, 6) ** 2 for k in range(6))
    assert round(float(var), 2) == 38.99 and round(math.sqrt(var), 1) == 6.2
    r = rng(4)
    waits = []
    for _ in range(20_000):
        seen, k = set(), 0
        while len(seen) < 6:
            seen.add(int(r.integers(6)))
            k += 1
        waits.append(k)
    assert abs(np.mean(waits) - 14.7) < 0.15


def test_q6():
    p = norm.cdf(-1 / math.sqrt(13))
    assert round(1 / math.sqrt(13), 4) == 0.2774 and round(p, 4) == 0.3908 and round(p, 3) == 0.391
    r = rng(5)
    x, y = r.normal(1, 2, 10**6), r.normal(2, 3, 10**6)
    assert abs((x > y).mean() - p) < 0.002
    assert abs(np.var(x - y) - 13) < 0.1


def test_q7():
    assert round(1 - 0.99**100, 3) == 0.634 and round(0.99**100, 3) == 0.366
    n = math.log(0.5) / math.log(0.99)
    assert round(n, 2) == 68.97 and math.ceil(n) == 69
    assert 0.99**69 < 0.5 < 0.99**68
    assert round(math.log(2), 2) == 0.69


def test_q8():
    exact = 1 - math.prod(1 - i / 10_000 for i in range(64))
    approx = 1 - math.exp(-64 * 63 / 20_000)
    assert round(exact, 3) == 0.183 and round(approx, 3) == 0.183
    assert 64 * 63 // 2 == 2016 and round(math.exp(-0.2016), 3) == 0.817
    assert round(math.comb(64, 2) / 10_000, 1) == 0.2
    r = rng(6)
    dup = [len(set(r.integers(0, 10_000, 64))) < 64 for _ in range(40_000)]
    assert abs(np.mean(dup) - exact) < 0.006
    assert round(math.sqrt(2 * 10_000 * math.log(2))) == 118


def test_q9():
    r = rng(7)
    u, v = r.random(10**6), r.random(10**6)
    assert abs(np.maximum(u, v).mean() - 2 / 3) < 0.002 and abs(np.minimum(u, v).mean() - 1 / 3) < 0.002
    assert math.isclose(integrate.quad(lambda x: x * 2 * x, 0, 1)[0], 2 / 3)
    assert abs(np.abs(u - v).mean() - 1 / 3) < 0.002
    for n in (3, 5):
        assert math.isclose(integrate.quad(lambda x, n=n: x * n * x ** (n - 1), 0, 1)[0], n / (n + 1))


def test_q10():
    p = 2 * norm.sf(3)
    assert round(p, 4) == 0.0027 and round(norm.sf(3), 5) == 0.00135
    assert round(1e6 * p, -2) == 2700
    assert round(2 * norm.sf(5) * 1e7, 1) == 5.7
    assert round(norm.isf(0.5e-6), 1) == 4.9
    assert round(2 * t.sf(3 * math.sqrt(3), 3), 3) == 0.014  # t_3 has standard deviation sqrt(3)
    assert 4.5 < 2 * t.sf(3 * math.sqrt(3), 3) / p < 5.5


def test_q11():
    meas = lambda a, f=0.1: a * (1 - f) + (1 - a) * f  # noqa: E731
    assert math.isclose(meas(0.8), 0.74)
    inv = lambda m: (m - 0.1) / 0.8  # noqa: E731
    assert math.isclose(inv(0.74), 0.8) and math.isclose(inv(0.9), 1.0)
    assert math.isclose(meas(1.0), 0.9) and math.isclose(meas(0.85) - meas(0.80), 0.8 * 0.05)
    r = rng(8)
    n = 10**6
    y = r.integers(0, 2, n)
    flip = r.random(n) < 0.1
    noisy = np.where(flip, 1 - y, y)
    right = r.random(n) < 0.8
    pred = np.where(right, y, 1 - y)
    assert abs((pred == noisy).mean() - 0.74) < 0.002


def test_q12():
    pairs = math.comb(10**5, 2)
    assert pairs == 4_999_950_000 and round(pairs / 2**32, 3) == 1.164
    assert round(math.exp(-pairs / 2**32), 2) == 0.31 and round(math.exp(-pairs / 2**32), 3) == 0.312
    assert round(pairs / 2**64 * 1e10, 1) == 2.7
    assert round(2**-32 * 1e10, 1) == 2.3
    assert round(math.sqrt(2 * 2**32 * math.log(2)), -3) == 77_000
    r = rng(9)  # scaled-down check of the Poisson count: 10^4 items in 2^26 buckets
    m, n = 2**26, 10**4
    lam = math.comb(n, 2) / m
    none = [len(np.unique(r.integers(0, m, n))) == n for _ in range(3000)]
    assert abs(np.mean(none) - math.exp(-lam)) < 0.03


def test_q13():
    h = sum(1 / k for k in range(1, 1001))
    assert round(h, 4) == 7.4855 and round(1000 * h) == 7485
    assert round(1000 * 0.999**1000, 1) == 367.7 and round(1000 * 0.999**1000) == 368
    assert round(1000 * math.log(2)) == 693
    r = rng(10)
    unseen = [1000 - len(np.unique(r.integers(0, 1000, 1000))) for _ in range(5000)]
    assert abs(np.mean(unseen) - 367.7) < 1.0
    waits = []
    for _ in range(300):
        seen, k = np.zeros(1000, bool), 0
        while not seen.all():
            seen[r.integers(0, 1000, 2000)] = True
            k += 2000
        waits.append(k)
    assert 6000 < np.mean(waits) < 9500  # coarse: batches of 2000 draws


def test_q14():
    h = sum(1 / k for k in range(1, 1001))
    assert round(h, 2) == 7.49
    assert round(sum(1 / k for k in range(501, 1001)), 2) == round(math.log(2), 2)
    r = rng(11)
    recs = []
    for _ in range(5000):
        s = r.standard_normal(1000)
        recs.append(int((s == np.maximum.accumulate(s)).sum()))
    assert abs(np.mean(recs) - h) < 0.1
    assert round(emax(1000), 2) == 3.24


def test_q15():
    assert round(1 / math.sqrt(math.pi), 3) == 0.564 and round(2 / math.sqrt(math.pi), 3) == 1.128
    assert math.isclose(emax(2), 1 / math.sqrt(math.pi), rel_tol=1e-9)
    assert math.isclose(emax(3), 3 / (2 * math.sqrt(math.pi)), rel_tol=1e-9) and round(emax(3), 3) == 0.846
    r = rng(12)
    x, y = r.standard_normal(10**6), r.standard_normal(10**6)
    assert abs(np.maximum(x, y).mean() - 0.564) < 0.003 and abs(np.abs(x - y).mean() - 1.128) < 0.004


def test_q16():
    rho = 0.8
    assert math.isclose(rho * 2, 1.6) and math.isclose(1 - rho**2, 0.36)
    r = rng(13)
    x = r.standard_normal(4 * 10**6)
    y = rho * x + math.sqrt(1 - rho**2) * r.standard_normal(x.size)
    near = np.abs(x - 2) < 0.02
    assert abs(y[near].mean() - 1.6) < 0.02 and abs(y[near].var() - 0.36) < 0.02


def test_q17():
    d = 768
    assert round(1 / math.sqrt(d), 4) == 0.0361
    p = 2 * norm.cdf(-0.1 * math.sqrt(d))
    assert round(0.1 * math.sqrt(d), 2) == 2.77 and round(p, 4) == 0.0056 and round(1 / p, -1) == 180
    r = rng(14)
    a = r.standard_normal((200_000, d)).astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    cos = np.sum(a[:100_000] * a[100_000:], axis=1)
    assert abs(cos.std() - 1 / math.sqrt(d)) < 3e-4
    assert abs((np.abs(cos) > 0.1).mean() - p) < 0.0008
    ang = r.uniform(0, 2 * math.pi, 1_000_000)
    assert abs(np.abs(np.cos(ang)).mean() - 2 / math.pi) < 0.002 and round(2 / math.pi, 2) == 0.64


def test_q18():
    r = rng(15)
    u = r.random(10**6)
    x = -np.log(u) / 2
    assert abs(x.mean() - 0.5) < 0.002 and abs((x > 1).mean() - math.exp(-2)) < 0.002
    assert round(math.exp(-2), 3) == 0.135
    s = np.sqrt(u)
    assert abs(s.mean() - 2 / 3) < 0.002 and abs((s < 0.5).mean() - 0.25) < 0.002
    assert abs((-2 * np.log(u)).mean() - 2) < 0.01  # the rate-1/2 mistake


def test_q19():
    assert 6 * 0.5 * 0.5 == 1.5
    r = rng(16)
    x, u = r.random(10**6), r.random(10**6)
    acc = u < 6 * x * (1 - x) / 1.5
    assert abs(acc.mean() - 2 / 3) < 0.002
    kept = x[acc]
    assert abs(kept.mean() - 0.5) < 0.002 and abs(kept.var() - 0.05) < 0.001  # Beta(2, 2)
    med3 = np.median(r.random((10**5, 3)), axis=1)
    assert abs(med3.var() - 0.05) < 0.001
    assert math.isclose(1.5**10, 57.6650390625)


def test_q20():
    for j in (1, 4, 10):
        p = F(1, j) * math.prod(F(i - 1, i) for i in range(j + 1, 11))
        assert p == F(1, 10)
    r = rng(17)
    counts = np.zeros(10)
    for _ in range(50_000):
        keep = 0
        for i in range(1, 10):
            if r.random() < 1 / (i + 1):
                keep = i
        counts[keep] += 1
    assert np.abs(counts / 50_000 - 0.1).max() < 0.006


def test_q21():
    def nucleus(p, top=0.8):
        c = np.cumsum(p)
        k = int(np.searchsorted(c, top - 1e-12) + 1)
        return np.array(p[:k]) / c[k - 1]

    a = nucleus(np.array([0.5, 0.2, 0.15, 0.1, 0.05]))
    assert len(a) == 3 and [round(v, 3) for v in a] == [0.588, 0.235, 0.176]
    assert len(nucleus(np.array([0.3, 0.25, 0.2, 0.15, 0.1]))) == 4
    assert len(nucleus(np.array([0.9, 0.05, 0.05]))) == 1


def test_q22():
    assert round(math.sqrt(1000 * 0.9 * 0.1), 2) == 9.49
    assert round(30 / math.sqrt(90), 1) == 3.2
    assert round(binom.cdf(869, 1000, 0.9), 5) == 0.00097
    assert round(norm.cdf((869.5 - 900) / math.sqrt(90)), 5) == 0.00065
    r = rng(18)
    active = r.binomial(1000, 0.9, 10**6)
    assert abs((active < 870).mean() - 0.00097) < 0.0002
    x = 3.0
    out = np.where(r.random(10**6) < 0.9, x / 0.9, 0.0)
    assert abs(out.mean() - x) < 0.01 and abs(out.var() - x**2 * (1 / 0.9 - 1)) < 0.02
    assert round(1 / 0.9 - 1, 2) == 0.11


def test_q23():
    assert 3000 / 10**6 == 0.003
    r = rng(19)  # Good-Turing on a Zipf sample: singleton share against the true unseen mass
    ranks = np.arange(1, 200_001)
    p = 1 / ranks**1.1
    p /= p.sum()
    sample = r.choice(ranks.size, size=10**6, p=p)
    counts = np.bincount(sample, minlength=ranks.size)
    singletons = (counts == 1).sum() / 10**6
    unseen_mass = p[counts == 0].sum()
    assert abs(singletons - unseen_mass) / unseen_mass < 0.1


def test_q24():
    p = norm.sf(4)
    assert round(p * 1e5, 2) == 3.17 and round(1e6 * p) == 32
    assert round(math.sqrt((1 - p) / (1e6 * p)), 3) == 0.178
    assert round((1 - p) / p / 0.01 / 1e6, 1) == 3.2
    m2 = integrate.quad(lambda x: norm.pdf(x) ** 2 / norm.pdf(x - 4), 4, 40)[0]
    rel = math.sqrt(m2 - p * p) / p
    assert round(rel, 2) == 2.12 and round((rel / 0.1) ** 2, -1) == 450
    r = rng(0)
    x = r.normal(4, 1, 10**6)
    w = np.exp(8 - 4 * x) * (x > 4)
    assert math.isclose(np.exp(8 - 4 * 4.5), norm.pdf(4.5) / norm.pdf(0.5))
    assert abs(w.mean() / p - 1) < 0.005 and round(abs(w.mean() / p - 1) * 100, 1) <= 0.3
    assert abs((x > 4).mean() - 0.5) < 0.002
    assert np.exp(8 - 4 * 4.0) == math.exp(-8)
    plain = (1 - p) / p
    rel9 = math.exp(81) * norm.sf(13) / p**2 - 1
    rel8 = math.exp(64) * norm.sf(12) / p**2 - 1
    assert round(rel9 / plain) == 29 and rel8 < plain
    # a normal at 4 with sd s: phi(x)^2/q(x) grows like exp((1/(2 s^2) - 1) x^2), divergent for s < 1/sqrt(2)
    for s, finite in ((0.69, False), (0.72, True)):
        assert (1 / (2 * s**2) - 1 < 0) == finite


def test_q25():
    for s, want in ((1, 0.368), (2, 0.0183)):
        assert round(math.exp(-(s**2)), 4 if s == 2 else 3) == want
    r = rng(20)
    w = np.exp(r.standard_normal(10**6))
    ess = w.sum() ** 2 / (w**2).sum() / w.size
    assert abs(ess - math.exp(-1)) < 0.01
    assert round(math.exp(-1) / math.exp(-4)) == 20  # twentyfold


def test_q26():
    z = np.array([1.0, 0.0, -1.0, 2.0])
    soft = np.exp(z) / np.exp(z).sum()
    r = rng(21)
    g = -np.log(-np.log(r.random((10**6, 4))))
    picks = np.bincount(np.argmax(z + g, axis=1), minlength=4) / 10**6
    assert np.abs(picks - soft).max() < 0.002
    noisy = np.bincount(np.argmax(z + r.standard_normal((10**6, 4)), axis=1), minlength=4) / 10**6
    assert np.abs(noisy - soft).max() > 0.02  # Gaussian noise gives a different distribution
    lam = np.array([1.0, 2.0, 3.0])
    share = integrate.quad(lambda s: lam[0] * math.exp(-lam[0] * s) * math.exp(-(lam[1] + lam[2]) * s), 0, 50)[0]
    assert math.isclose(share, 1 / 6)


def test_q27():
    assert 500 * 2 == 1000 and 500 * 1 + 500 * 4 == 2500 and math.sqrt(2500) == 50
    r = rng(22)
    n = r.poisson(500, 200_000)
    tot = np.array([r.normal(2, 1, k).sum() for k in n[:20_000]])
    assert abs(tot.mean() - 1000) < 1.5 and abs(tot.var() - 2500) < 80
    assert 500**2 * 4 / 500 == 2000


def test_q28():
    m = norm.pdf(1) / norm.sf(1)
    assert round(m, 3) == 1.525 and round(norm.pdf(1), 4) == 0.2420 and round(norm.sf(1), 4) == 0.1587
    z = rng(23).standard_normal(4 * 10**6)
    assert abs(z[z > 1].mean() - m) < 0.005


def test_q29():
    assert 60 * 50 / 30 == 100 and 60 + 50 - 30 == 80 and 50 / (30 / 60) == 100
    r = rng(24)
    est = []
    for _ in range(4000):
        a, b = r.random(100) < 0.6, r.random(100) < 0.5
        if (a & b).sum():
            est.append(a.sum() * b.sum() / (a & b).sum())
    assert abs(np.median(est) - 100) < 3
    # heterogeneous catchability biases it low
    easy = np.r_[np.full(50, 0.9), np.full(50, 0.2)]
    est = []
    for _ in range(4000):
        a, b = r.random(100) < easy, r.random(100) < easy
        est.append(a.sum() * b.sum() / max((a & b).sum(), 1))
    assert np.median(est) < 90


def test_q30():
    assert math.isclose(0.7**3 + 3 * 0.7**2 * 0.3, 0.784) and math.isclose(0.7**3, 0.343)
    assert math.isclose(3 * 0.49 * 0.3, 0.441)
    assert round(1 - binom.cdf(2, 5, 0.7), 3) == 0.837
    assert math.isclose(0.95 * 0.84 + 0.05 * 0.36, 0.816)
    r = rng(25)
    a, c = r.random(10**6) < 0.7, r.random(10**6) < 0.7
    assert abs((a.astype(int) * 2 + c >= 2).mean() - 0.7) < 0.002  # a copied twice decides alone
    b = r.random(10**6) < 0.7
    assert abs((a.astype(int) + b + c >= 2).mean() - 0.784) < 0.002


def test_q31():
    n = math.log(0.05) / math.log(0.999)
    assert round(n, 1) == 2994.2 and math.ceil(n) == 2995
    assert round(0.999**1000, 2) == 0.37
    assert round(1 - 0.05 ** (1 / 1000), 4) == 0.003
    assert round(math.log(0.05), 1) == -3.0
    assert round(1 - 0.05 ** (1 / 1000), 4) == 0.0030 and round(3 / 1000, 4) == 0.003


def test_q32():
    assert math.isclose(sum(1 / math.factorial(n) for n in range(20)), math.e)
    r = rng(26)
    counts, totals = [], []
    for _ in range(200_000):
        s, k = 0.0, 0
        while s <= 1:
            s += r.random()
            k += 1
        counts.append(k)
        totals.append(s)
    assert abs(np.mean(counts) - math.e) < 0.01
    assert abs(np.mean(np.array(counts) == 2) - 0.5) < 0.005
    assert abs(np.mean(totals) - math.e / 2) < 0.005 and round(math.e / 2, 2) == 1.36


def test_q33():
    m = emax(100)
    assert round(m, 3) == 2.508 and round(math.sqrt(2 * math.log(100)), 2) == 3.03
    assert round(0.5 * m, 2) == 1.25 and round(0.5 * 0.5 * m, 2) == 0.63
    assert round(0.5 * math.sqrt(0.75), 2) == 0.43
    r = rng(27)
    z0 = r.standard_normal((20_000, 1))
    zi = r.standard_normal((20_000, 100))
    noise = 0.5 * (math.sqrt(0.75) * z0 + 0.5 * zi)
    assert abs(noise.max(axis=1).mean() - 0.627) < 0.01
    assert abs((0.5 * zi).max(axis=1).mean() - 1.254) < 0.01
    assert emax(10_000) < 4 < emax(30_000)


def test_q34():
    cand = lambda j, r=8, b=16: 1 - (1 - j**r) ** b  # noqa: E731
    assert round(cand(0.8), 3) == 0.947 and round(cand(0.5), 3) == 0.061
    assert round(0.8**8, 3) == 0.168 and round(0.5**8, 4) == 0.0039
    assert round((1 / 16) ** (1 / 8), 2) == 0.71 and round(16 ** (-1 / 8), 3) == 0.707
    assert round(math.sqrt(0.25 / 128), 3) == 0.044
    assert round(cand(0.5, 10, 12) * 100, 1) == 1.2 and round(cand(0.8, 10, 12) * 100) == 74
    # MinHash agreement rate equals Jaccard similarity
    r = rng(28)
    a, b = set(range(0, 150)), set(range(50, 200))
    jac = len(a & b) / len(a | b)
    agree = 0
    for _ in range(4000):
        perm = r.permutation(200)
        agree += min(perm[list(a)]) == min(perm[list(b)])
    assert abs(agree / 4000 - jac) < 0.02


def test_q35():
    w = np.array([1.0, 2.0, 3.0, 4.0])
    r = rng(29)
    u = r.random((10**6, 4))
    picks = np.bincount(np.argmax(u ** (1 / w), axis=1), minlength=4) / 10**6
    assert np.abs(picks - w / w.sum()).max() < 0.002
    u2 = r.random((10**6, 2))
    wrong = (2 * u2[:, 1] > u2[:, 0]).mean()
    assert abs(wrong - 0.75) < 0.002
    z = np.log(w)
    assert np.allclose(np.log(u[:5] ** (1 / w)), -np.exp(-z) * -np.log(u[:5]))
