"""Every number printed in the answers to Book 20, chapter 6 (Information Theory): exact values, then simulations."""

import heapq
import itertools
import math

import numpy as np
from scipy import integrate, optimize, stats

NONNUMERIC = {}
LN2 = math.log(2)


def h2(ps):
    return -sum(p * math.log2(p) for p in ps if p > 0)


def kl(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q, strict=True) if a > 0)


def huffman_lengths(ps):
    heap = [(p, i, [i]) for i, p in enumerate(ps)]
    heapq.heapify(heap)
    lengths, n = [0] * len(ps), len(ps)
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        for s in a[2] + b[2]:
            lengths[s] += 1
        heapq.heappush(heap, (a[0] + b[0], n, a[2] + b[2]))
        n += 1
    return lengths


def test_q1():
    assert h2([1 / 8] * 8) == 3
    h = h2([0.65] + [0.05] * 7)
    assert round(h, 3) == 1.917 and round(0.65 * -math.log2(0.65), 3) == 0.404 and round(0.35 * -math.log2(0.05), 3) == 1.513
    assert round((3 - h) * 1e6 / 8 / 1000) == 135
    rolls = np.random.default_rng(0).choice(8, 200_000, p=[0.65] + [0.05] * 7)
    f = np.bincount(rolls) / rolls.size
    assert abs(h2(f) - h) < 0.01


def test_q2():
    h = -0.01 * math.log(0.01) - 0.99 * math.log(0.99)
    assert round(h, 3) == 0.056 and round(-0.01 * math.log(0.01), 4) == 0.0461 and round(-0.99 * math.log(0.99), 4) == 0.0099
    assert h < 0.06 and 1 - 0.06 / h < 0


def test_q3():
    a, b, c = -math.log(0.9), -math.log(0.1), -math.log(1e-6)
    assert round(a, 3) == 0.105 and round(b, 2) == 2.30 and round(c, 1) == 13.8 and round(c / a) == 131


def test_q4():
    assert round(math.exp(3), 1) == 20.1 and round(math.exp(2.9), 1) == 18.2
    assert round(1 - math.exp(-0.1), 3) == 0.095 and round(3 / LN2, 2) == 4.33
    assert math.isclose(math.exp(3) / math.exp(2.9), math.exp(4) / math.exp(3.9))


def test_q5():
    a, b = kl([0.5, 0.5], [0.9, 0.1]), kl([0.9, 0.1], [0.5, 0.5])
    assert round(a, 3) == 0.511 and round(b, 3) == 0.368 and round(math.log(5), 2) == 1.61
    assert round(a / LN2, 3) == 0.737 and round(b / LN2, 3) == 0.531
    assert math.isclose(a, stats.entropy([0.5, 0.5], [0.9, 0.1]))


def test_q6():
    joint = np.zeros((6, 2))
    for x in range(1, 7):
        joint[x - 1, x % 2] = 1 / 6
    hx, hy, hxy = h2(joint.sum(1)), h2(joint.sum(0)), h2(joint.ravel())
    assert round(hx, 3) == 2.585 and hy == 1 and round(hxy - hy, 3) == 1.585 and math.isclose(hx + hy - hxy, 1)
    j3 = np.zeros((6, 3))
    for x in range(1, 7):
        j3[x - 1, x % 3] = 1 / 6
    assert round(h2(j3.sum(1)) + h2(j3.sum(0)) - h2(j3.ravel()), 3) == 1.585


def test_q7():
    p = [0.4, 0.3, 0.2, 0.1]
    lengths = huffman_lengths(p)
    assert lengths == [1, 2, 3, 3] and math.isclose(np.dot(p, lengths), 1.9)
    assert round(h2(p), 3) == 1.846 and round(1.9 - h2(p), 3) == 0.054
    assert [round(-math.log2(x), 2) for x in p] == [1.32, 1.74, 2.32, 3.32]
    assert math.isclose(sum(x * math.ceil(-math.log2(x)) for x in p), 2.4)
    pairs = [a * b for a, b in itertools.product(p, p)]
    assert round(np.dot(pairs, huffman_lengths(pairs)) / 2, 3) == 1.865


def test_q8():
    t = [0.91] + [0.01] * 9
    floor = h2(t) * LN2
    assert round(floor, 3) == 0.500 and round(-0.91 * math.log(0.91), 3) == 0.086 and round(-0.09 * math.log(0.01), 3) == 0.414
    assert round(h2([0.9] + [0.1 / 9] * 9) * LN2, 3) == 0.545
    # minimise the cross-entropy over softmax logits: the minimum is the floor
    ce = lambda z: -np.dot(t, z - np.log(np.exp(z).sum()))  # noqa: E731
    res = optimize.minimize(ce, np.zeros(10))
    assert abs(res.fun - floor) < 1e-6


def test_q9():
    def g(m1, v1, m2, v2):
        return 0.5 * math.log(v2 / v1) + (v1 + (m1 - m2) ** 2) / (2 * v2) - 0.5

    assert math.isclose(g(0, 1, 1, 1), 0.5) and round(g(0, 1, 0, 4), 3) == 0.318 and round(g(0, 4, 0, 1), 3) == 0.807

    def numeric(m1, s1, m2, s2):
        f = lambda x: stats.norm.pdf(x, m1, s1) * (stats.norm.logpdf(x, m1, s1) - stats.norm.logpdf(x, m2, s2))  # noqa: E731
        return integrate.quad(f, -40, 40)[0]

    assert math.isclose(numeric(0, 1, 0, 2), g(0, 1, 0, 4), rel_tol=1e-7)
    assert math.isclose(numeric(0, 2, 0, 1), g(0, 4, 0, 1), rel_tol=1e-7)


def test_q10():
    xs = np.linspace(-15, 15, 30_001)
    dx = xs[1] - xs[0]
    p = 0.5 * stats.norm.pdf(xs, -3, 1) + 0.5 * stats.norm.pdf(xs, 3, 1)

    def rev(th):
        q = stats.norm.pdf(xs, th[0], math.exp(th[1]))
        return np.sum(q * (np.log(q + 1e-300) - np.log(p))) * dx

    def fwd(th):
        return np.sum(p * (np.log(p) - stats.norm.logpdf(xs, th[0], math.exp(th[1])))) * dx

    assert math.isclose(np.sum(p * xs * xs) * dx, 10, rel_tol=1e-6)
    f = optimize.minimize(fwd, [1.0, 0.0])
    assert abs(f.x[0]) < 1e-3 and abs(math.exp(2 * f.x[1]) - 10) < 1e-3 and round(f.fun, 3) == 0.462
    r = optimize.minimize(rev, [2.0, 0.0])
    assert round(r.x[0], 2) == 2.98 and round(math.exp(r.x[1]), 2) == 1.02 and round(r.fun, 3) == 0.689
    assert round(rev([0, math.log(math.sqrt(10))]), 3) == 0.938 and round(fwd(r.x), 2) == 7.86
    assert rev([0, math.log(math.sqrt(10))]) > r.fun


def test_q11():
    j = [0.4, 0.1, 0.1, 0.4]
    assert round(h2(j), 3) == 1.722 and round(2 - h2(j), 3) == 0.278
    alt = 2 * 0.4 * math.log2(1.6) + 2 * 0.1 * math.log2(0.4)
    assert math.isclose(alt, 2 - h2(j)) and round(h2([0.2, 0.8]), 3) == 0.722
    assert round(1 / (2 * 50 * LN2), 3) == 0.014
    r = np.random.default_rng(1)
    est = []
    for _ in range(4000):
        x, y = r.integers(0, 2, 50), r.integers(0, 2, 50)
        c = np.histogram2d(x, y, bins=2)[0].ravel() / 50
        est.append(h2(np.r_[x.mean(), 1 - x.mean()]) + h2(np.r_[y.mean(), 1 - y.mean()]) - h2(c))
    assert abs(np.mean(est) - 1 / (2 * 50 * LN2)) < 0.003


def test_q12():
    assert round(1 - h2([0.1, 0.9]), 3) == 0.531 and math.isclose(2 * 0.1 * 0.9, 0.18)
    assert round(1 - h2([0.18, 0.82]), 3) == 0.320
    assert round(h2([0.1, 0.9]), 3) == 0.469 and round(h2([0.18, 0.82]), 3) == 0.680
    r = np.random.default_rng(2)
    x = r.integers(0, 2, 400_000)
    z = x ^ (r.random(x.size) < 0.1) ^ (r.random(x.size) < 0.1)
    assert abs((x != z).mean() - 0.18) < 0.003


def test_q13():
    p, q = [0.7, 0.2, 0.05, 0.05], [0.6, 0.3, 0.05, 0.05]
    hp, k = h2(p) * LN2, kl(p, q)
    assert round(hp, 3) == 0.871 and round(k, 3) == 0.027 and round(hp + k, 3) == 0.898
    assert round(0.7 * math.log(0.7 / 0.6), 3) == 0.108 and round(0.2 * math.log(0.2 / 0.3), 3) == -0.081
    # same gradient: the logit gradient of both losses is q - p
    z = np.log(q)
    eps = 1e-6
    for i in range(4):
        e = np.zeros(4)
        e[i] = eps
        ce = lambda zz: -np.dot(p, zz - np.log(np.exp(zz).sum()))  # noqa: E731
        d = (ce(z + e) - ce(z - e)) / (2 * eps)
        assert abs(d - (q[i] - p[i])) < 1e-6


def test_q14():
    l1, l2 = -math.log(0.8), -math.log(0.2)
    assert round(l1, 3) == 0.223 and round(l2, 3) == 1.609 and round((l1 + l2) / 2, 3) == 0.916
    assert round(-math.log(0.5), 3) == 0.693 and round((l1 + l2) / 2 - math.log(2), 3) == 0.223
    r = np.random.default_rng(8)
    z1 = r.normal(0, 2, (5000, 30))
    z2 = z1 + r.normal(0, 1.5, z1.shape)
    p1 = np.exp(z1) / np.exp(z1).sum(1, keepdims=True)
    p2 = np.exp(z2) / np.exp(z2).sum(1, keepdims=True)
    y = r.integers(0, 30, 5000)
    i = np.arange(5000)
    loss1, loss2 = -np.log(p1[i, y]).mean(), -np.log(p2[i, y]).mean()
    arith = -np.log(0.5 * (p1 + p2)[i, y]).mean()
    g = np.sqrt(p1 * p2)
    geo = -np.log((g / g.sum(1, keepdims=True))[i, y]).mean()
    assert arith < (loss1 + loss2) / 2 and geo < (loss1 + loss2) / 2
    assert np.all(-np.log(0.5 * (p1 + p2)[i, y]) <= -0.5 * (np.log(p1[i, y]) + np.log(p2[i, y])) + 1e-12)


def test_q15():
    hr = h2([0.9, 0.1])
    assert round(hr, 3) == 0.469 and round(1 - hr, 3) == 0.531
    assert round(-0.9 * math.log2(0.9), 3) == 0.137 and round(-0.1 * math.log2(0.1), 3) == 0.332
    r = np.random.default_rng(3)
    s = np.cumsum(r.random(500_000) < 0.1) % 2
    assert abs(s.mean() - 0.5) < 0.01
    pairs = np.bincount(2 * s[:-1] + s[1:], minlength=4) / (s.size - 1)
    cond = h2(pairs) - h2([s[:-1].mean(), 1 - s[:-1].mean()])
    assert abs(cond - hr) < 0.005
    runs = np.diff(np.flatnonzero(np.diff(s) != 0))
    assert abs(runs.mean() - 10) < 0.2


def test_q16():
    assert math.isclose(0.05 * 0.02 * 500, 0.5) and round(math.exp(10), -3) == 22_000
    r = np.random.default_rng(4)
    logits = r.normal(0, 1, (2000, 50))
    pol = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    ref_logits = logits + r.normal(0, 0.2, logits.shape)
    ref = np.exp(ref_logits) / np.exp(ref_logits).sum(1, keepdims=True)
    true = (pol * np.log(pol / ref)).sum(1)
    u = r.random((2000, 1))
    tok = (pol.cumsum(1) < u).sum(1)
    lr = np.log(pol[np.arange(2000), tok] / ref[np.arange(2000), tok])
    ratio = 1 / np.exp(lr)
    k3 = (ratio - 1) - np.log(ratio)
    assert (lr < 0).mean() > 0.2 and (k3 >= 0).all()
    assert abs(lr.mean() - true.mean()) < 4 * lr.std() / math.sqrt(2000)
    assert abs(k3.mean() - true.mean()) < 4 * k3.std() / math.sqrt(2000)
    assert k3.std() < lr.std()
    clipped = np.maximum(lr, 0).mean()
    assert clipped > true.mean() + 3 * lr.std() / math.sqrt(2000)


def test_q17():
    assert round(math.log(1000), 2) == 6.91 and round(1000 * (1 - (1 - 1 / 1000) ** 1000)) == 632
    r = np.random.default_rng(5)
    plug, mm = [], []
    for _ in range(1000):
        c = np.bincount(r.integers(0, 1000, 1000), minlength=1000)
        p = c[c > 0] / 1000
        h = -(p * np.log(p)).sum()
        plug.append(h)
        mm.append(h + (p.size - 1) / 2000)
    assert round(np.mean(plug), 2) == 6.33 and round(math.log(1000) - np.mean(plug), 2) == 0.57
    assert round(np.mean(mm), 2) == 6.65 and round(631 / 2000, 2) == 0.32
    big = []
    for _ in range(200):
        c = np.bincount(r.integers(0, 1000, 10_000), minlength=1000) / 10_000
        big.append(-(c[c > 0] * np.log(c[c > 0])).sum())
    assert round(math.log(1000) - 999 / 20_000, 3) == 6.858 and abs(np.mean(big) - 6.858) < 0.003


def test_q18():
    m_on_p = 0.5  # on p's support the mixture density is half of p's
    js = 0.5 * math.log(1 / m_on_p) + 0.5 * math.log(1 / m_on_p)
    assert math.isclose(js, LN2)
    a = np.random.default_rng(6).random(100_000)
    assert abs(stats.wasserstein_distance(a, a + 5) - 5) < 1e-9 and abs(stats.wasserstein_distance(a, a + 2) - 2) < 1e-9
    # a binned Jensen--Shannon on the line stays at ln 2 until the supports meet
    bins = np.linspace(-1, 8, 901)
    for shift, expect in ((5, LN2), (2, LN2), (0.5, None)):
        hp, _ = np.histogram(a, bins)
        hq, _ = np.histogram(a + shift, bins)
        p, q = hp / hp.sum(), hq / hq.sum()
        val = 0.5 * kl(p, (p + q) / 2) + 0.5 * kl(q, (p + q) / 2)
        if expect:
            assert math.isclose(val, expect, rel_tol=1e-12)
        else:
            assert val < LN2 - 0.1


def test_q19():
    hyx = math.log2(10) - 2
    assert round(math.log2(10), 2) == 3.32 and round(hyx, 2) == 1.32

    def hb(e):
        return -(e * math.log2(e) + (1 - e) * math.log2(1 - e))

    pe = optimize.brentq(lambda e: hb(e) + e * math.log2(9) - hyx, 1e-9, 0.9)
    assert round(pe, 3) == 0.193 and round((hyx - 1) / math.log2(10), 3) == 0.097
    # the bound is reached when the right class has 1 - pe and the rest share pe evenly
    cond = [1 - pe] + [pe / 9] * 9
    assert math.isclose(h2(cond), hyx, rel_tol=1e-9)


def test_q20():
    per = -0.5 * math.log(1 - 0.81)
    assert round(per, 3) == 0.830 and round(20 * per, 1) == 16.6 and round(math.log(256), 2) == 5.55
    assert 1.5e7 < math.exp(20 * per) < 1.7e7
    r = np.random.default_rng(7)
    d, rho, s2 = 20, 0.9, 1 - 0.81

    def infonce(batch):
        x = r.standard_normal((batch, d))
        y = rho * x + math.sqrt(s2) * r.standard_normal((batch, d))
        diff = y[None, :, :] - rho * x[:, None, :]
        f = -(diff**2).sum(-1) / (2 * s2) - 0.5 * d * math.log(s2) + (y[None, :, :] ** 2).sum(-1) / 2
        m = f.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(f - m).sum(1))
        return np.mean(np.diag(f) - lse) + math.log(batch)

    vals = [infonce(256) for _ in range(10)]
    assert np.mean(vals) <= math.log(256) and math.log(256) - np.mean(vals) < 0.01
    assert abs(infonce(512) - np.mean(vals) - LN2) < 0.02
    # a weak dependence is estimated faithfully at the same batch size
    d, rho, s2 = 1, 0.5, 0.75
    weak = np.mean([infonce(256) for _ in range(40)])
    assert abs(weak - (-0.5 * math.log(0.75))) < 0.02
