"""Every number printed in the answers to Book 20, chapter 28 (Recommendation and Ranking): graded and binary ranking
metrics and their averaging, retrieval cost and sparsity, position bias by hand, calibration after negative
downsampling, a uniformly sampled softmax, pairwise gradients and swap values, reweighted-click variance, ratings
missing by taste, an exploration budget, a Polya urn, the rank of dot-product scores, a cascade, skip-above pairs, greedy
lock-in, the inner-product-to-distance reduction, delayed labels, and a position-based click model fitted by EM."""

import math

import numpy as np
from scipy import stats

NONNUMERIC = {}


def dcg(rels, exponential=True):
    return sum(((2**r - 1) if exponential else r) / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg(rels, exponential=True):
    return dcg(rels, exponential) / dcg(sorted(rels, reverse=True), exponential)


LIST = [3, 2, 0, 1, 2]


def test_q1():
    assert round(dcg(LIST), 2) == 10.48 and round(dcg(sorted(LIST, reverse=True)), 2) == 10.82
    assert round(ndcg(LIST), 3) == 0.969 and round(ndcg(LIST, False), 3) == 0.960
    assert round(dcg(LIST, False), 2) == 5.47 and round(dcg(sorted(LIST, reverse=True), False), 2) == 5.69
    assert [round(1 / math.log2(i + 2), 3) for i in range(5)] == [1.0, 0.631, 0.5, 0.431, 0.387]


def avg_precision(hits, n_rel):
    found, total = 0, 0.0
    for i, h in enumerate(hits):
        if h:
            found += 1
            total += found / (i + 1)
    return total / n_rel


def test_q2():
    x, y = [1, 0, 0, 0, 1], [0, 1, 1, 0, 0]
    assert (sum(x[:3]) / 3, sum(x[:3]) / 2, 1 / (x.index(1) + 1), avg_precision(x, 2)) == (1 / 3, 0.5, 1.0, 0.7)
    assert (sum(y[:3]) / 3, sum(y[:3]) / 2, 1 / (y.index(1) + 1)) == (2 / 3, 1.0, 0.5)
    assert round(avg_precision(y, 2), 3) == 0.583


def test_q3():
    n, d = 10_000_000, 128
    assert n * d * 4 / 1e9 == 5.12 and n * d == 1.28e9 and n * d / 1e9 == 1.28 and n * 1e6 == 1e13
    assert round(1e6 / d, -3) == 8000


def test_q4():
    assert 50e6 / (1e6 * 1e5) == 5e-4 and (1e6 + 1e5) * 64 == 70.4e6 and round(70.4e6 * 4 / 1e6) == 282
    assert 1e11 * 4 / 1e9 == 400 and round(1e11 / 70.4e6, -2) == 1400


def test_q5():
    assert round(0.1 * 3, 6) == 0.3 and round(0.2 / 3, 3) == 0.067 and round(0.3 + 0.2 / 3, 3) == 0.367


def unsample(q, w=0.1):
    return q / (q + (1 - q) / w)


def test_q6():
    assert [round(unsample(q), 3) for q in (0.5, 0.1)] == [0.091, 0.011] and round(unsample(0.02), 4) == 0.0020
    p = 0.01
    odds = p / (1 - p) * 10
    assert round(odds, 3) == 0.101 and round(odds / (1 + odds), 3) == 0.092
    rng = np.random.default_rng(0)
    y = rng.random(2_000_000) < 0.01
    keep = y | (rng.random(y.size) < 0.1)
    assert abs(y[keep].mean() - 0.092) < 0.002


def test_q7():
    n, k = 1e6, 1000
    assert round(math.log(n / k), 2) == 6.91 and round(1 / (1 + k), 4) == 0.001
    assert abs(1 / (1 + k * n / k) - 1e-6) < 1e-9
    z = n - 1 + 1 + math.exp(15)
    assert round(z / 1e6, 2) == 4.27 and round(math.log(z / 1e6), 2) == 1.45
    big = 1e6 + 1000 * math.exp(15)
    assert round(1000 * math.exp(15) / 1e9, 2) == 3.27 and round(math.log(big / z), 2) == 6.64
    assert round(1 - (1 - 1e-6) ** 1000, 4) == 0.001
    # unbiased on average: E[estimate] = Z
    expected = (1 - 1e-3) * (1 + (n - 1) / n * 1e6) + 1e-3 * (1 + 999e3 + 1000 * math.exp(15))
    assert abs(expected / z - 1) < 1e-3
    # but the log is biased low (Jensen)
    assert round(0.999 * -math.log(z / 1e6) + 0.001 * math.log(big / z), 2) == -1.44


def test_q8():
    out = []
    for d in (0, 2, -2):
        out.append((round(-math.log(1 / (1 + math.exp(-d))), 3), round(1 / (1 + math.exp(d)), 3)))
    assert out == [(0.693, 0.5), (0.127, 0.119), (2.127, 0.881)]

    def swapped(i, j):
        m = LIST[:]
        m[i], m[j] = m[j], m[i]
        return ndcg(m) - ndcg(LIST)

    assert [round(swapped(*p), 3) for p in ((1, 2), (2, 3), (2, 4), (0, 4))] == [-0.036, 0.006, 0.031, -0.227]


def test_q9():
    r = 0.2
    v = [r * (1 / t - r) for t in (1, 0.5, 0.25, 0.125)]
    assert [round(x, 2) for x in v] == [0.16, 0.36, 0.76, 1.56] and round(1000 * v[3] / v[0]) == 9750
    rng = np.random.default_rng(0)
    looked = rng.random(400_000) < 0.125
    est = (looked & (rng.random(looked.size) < r)) / 0.125
    assert abs(est.var() - 1.56) < 0.03 and abs(est.mean() - r) < 0.005


def test_q10():
    p = {1: 0.1, 2: 0.1, 3: 0.1, 4: 0.5, 5: 0.5}
    share = sum(p.values()) / 5
    mean = sum(k * v for k, v in p.items()) / sum(p.values())
    assert round(share, 2) == 0.26 and round(mean, 2) == 3.92 and round(1.0 / 1.3, 2) == 0.77


def test_q11():
    n = 1.96**2 * 0.02 * 0.98 / 0.006**2
    assert round(n, -1) == 2090 and round(1000 * n / 50e6, 3) == 0.042
    lost = 0.015 * 1000 * n
    assert round(lost, -2) == 31_400 and 0.03 * 50e6 == 1.5e6 and round(lost / 1.5e6, 3) == 0.021


def test_q12():
    assert round(2 * stats.beta.sf(0.8, 1, 1), 6) == 0.4 and round(2 * stats.beta.sf(0.8, 10, 10), 3) == 0.003
    assert 2 * stats.beta.sf(0.8, 100, 100) < 1e-15 and round(math.sqrt(0.25 / 21), 2) == 0.11
    rng = np.random.default_rng(0)
    runs = 4000
    a, b = np.ones(runs), np.ones(runs)
    for _ in range(2000):
        first = rng.random(runs) < a / (a + b)
        a += first
        b += ~first
    share = a / (a + b)
    assert abs(((share > 0.8) | (share < 0.2)).mean() - 0.4) < 0.03


def test_q13():
    eye = np.eye(3)
    assert np.allclose(np.linalg.svd(eye, compute_uv=False), 1) and np.linalg.matrix_rank(eye) == 3
    p1 = np.diag([1.0, 1, 0])
    p2 = eye - np.ones((3, 3)) / 3
    for p in (p1, p2):
        assert np.linalg.matrix_rank(p) == 2 and abs(np.linalg.norm(eye - p) - 1) < 1e-12
    assert np.allclose(np.diag(p2), 2 / 3) and np.isclose(p2[0, 1], -1 / 3) and (p2.argmax(1) == [0, 1, 2]).all()
    angles = 2 * np.pi * np.arange(7) / 7
    pts = np.column_stack([np.cos(angles), np.sin(angles)])
    s = pts @ pts.T
    assert (s.argmax(1) == np.arange(7)).all() and np.isclose(1 - np.sort(s[0])[-2], 1 - math.cos(2 * np.pi / 7))


def test_q14():
    assert round(0.8 * 0.7, 2) == 0.56 and round((1 + 1 / 3) / 2, 3) == 0.667 and 4 / 10 == 0.4


def cascade(r):
    reach, clicks, reaches = 1.0, [], []
    for x in r:
        reaches.append(reach)
        clicks.append(reach * x)
        reach *= 1 - x
    return clicks, reaches


def test_q15():
    clicks, reach = cascade([0.5, 0.4, 0.3])
    assert [round(c, 3) for c in clicks] == [0.5, 0.2, 0.09] and [round(x, 3) for x in reach] == [1, 0.5, 0.3]
    assert [round(c / x, 3) for c, x in zip(clicks, reach, strict=True)] == [0.5, 0.4, 0.3]
    c2, r2 = cascade([0.4, 0.5, 0.3])
    assert [round(c, 3) for c in c2] == [0.4, 0.3, 0.09] and round(r2[1], 3) == 0.6
    assert round(c2[1] / reach[1], 3) == 0.6 and round(c2[2] / reach[2], 3) == 0.3


def test_q16():
    c = [t * 0.3 for t in (1, 0.5, 0.25)]
    pairs = c[1] * (1 - c[0]) + c[2] * ((1 - c[0]) + (1 - c[1]))
    assert [round(x, 3) for x in c] == [0.3, 0.15, 0.075] and round(c[1] * (1 - c[0]), 3) == 0.105
    assert round(c[2] * (0.7 + 0.85), 3) == 0.116 and round(pairs, 3) == 0.221
    rng = np.random.default_rng(0)
    clk = rng.random((200_000, 3)) < np.array(c)
    up = clk[:, 1] & ~clk[:, 0]
    deep = clk[:, 2].astype(int) * ((~clk[:, 0]).astype(int) + (~clk[:, 1]).astype(int))
    assert abs((up.astype(int) + deep).mean() - 0.221) < 0.003
    # inverse-propensity weighted clicks are the same at every position, as equal relevances require
    ips = clk.mean(0) / np.array([1, 0.5, 0.25])
    assert np.allclose(ips, 0.3, atol=0.01)


def lockin(seed=0, runs=2000, steps=20_000, prior=(0.0, 0.0), detail=False):
    rng = np.random.default_rng(seed)
    p = np.array([0.05, 0.06])
    n = np.full((runs, 2), 100.0)
    c = rng.binomial(100, p, size=(runs, 2)).astype(float)
    first = c.copy()
    clicks, shown_better = np.zeros(runs), np.zeros(runs)
    idx = np.arange(runs)
    for _ in range(steps):
        est = (c + prior[0]) / (n + prior[1])
        pick = ((est[:, 1] > est[:, 0]) | ((est[:, 1] == est[:, 0]) & (rng.random(runs) < 0.5))).astype(int)
        clicked = rng.random(runs) < p[pick]
        n[idx, pick] += 1
        c[idx, pick] += clicked
        clicks += clicked
        shown_better += pick
    if detail:
        return shown_better / steps < 0.5, first
    return (shown_better / steps < 0.5).mean(), clicks.mean()


def test_q17():
    rate, clicks = lockin()
    assert round(rate, 2) == 0.29 and round(clicks) == 1142 and round(1200 - clicks) == 58
    assert round((1200 - clicks) / 1200, 2) == 0.05 and round(stats.binom.cdf(4, 100, 0.06), 3) == 0.277
    assert round(0.29 * 200) == 58
    rate_opt, _ = lockin(prior=(5.0, 10.0))
    assert rate_opt == 189 / 2000
    # seed 0 is one batch: four batches give 29-30 % and 9-10 %
    rates = [rate] + [lockin(s)[0] for s in (1, 2, 3)]
    opts = [rate_opt] + [lockin(s, prior=(5.0, 10.0))[0] for s in (1, 2, 3)]
    assert min(rates) == 575 / 2000 and max(rates) == 604 / 2000  # 28.75 and 30.2 %
    assert min(opts) == 189 / 2000 and max(opts) == 199 / 2000  # 9.45 and 9.95 %
    # a low first draw locks in only if the worse item also starts ahead (ties split)
    pw, pb = stats.binom.pmf(np.arange(101), 100, 0.05), stats.binom.pmf(np.arange(101), 100, 0.06)
    assert round(sum(pb[k] * (pw[k + 1 :].sum() + 0.5 * pw[k]) for k in range(5)), 2) == 0.21
    locked, first = lockin(detail=True)
    assert round((locked & (first[:, 1] >= 5)).mean(), 2) == 0.10


def test_q18():
    u = np.array([1.0, 0])
    x = np.array([[0.9, 0], [1.2, 1.6], [0.6, 0.8]])
    assert list(x @ u) == [0.9, 1.2, 0.6] and np.allclose(x @ u / np.linalg.norm(x, axis=1), [1, 0.6, 0.6])
    m = np.linalg.norm(x, axis=1).max()
    aug = np.column_stack([x, np.sqrt(m**2 - (x**2).sum(1))])
    q = np.array([1.0, 0, 0])
    d2 = ((aug - q) ** 2).sum(1)
    assert m == 2 and np.allclose(d2, [3.2, 2.6, 3.8]) and d2.argmin() == (x @ u).argmax()
    assert [round(v, 3) for v in aug[:, 2]] == [1.786, 0.0, 1.732] and np.allclose(np.linalg.norm(aug, axis=1), 2)


def test_q19():
    seen7 = 1 - 2 / 7 * (1 - math.exp(-3.5))
    seen1 = 1 - 2 * (1 - math.exp(-0.5))
    assert round(seen7, 3) == 0.723 and round(0.05 * seen7, 4) == 0.0361 and round(seen1, 3) == 0.213
    assert round(1 - math.exp(-3.5), 2) == 0.97
    rng = np.random.default_rng(0)
    age = rng.uniform(0, 7, 1_000_000)
    conv = rng.random(age.size) < 0.05
    delay = rng.exponential(2, age.size)
    assert abs((conv & (delay < age)).mean() - 0.0361) < 0.0005


def simulate(seed, n_items=20, k=10, pages=20_000):
    rng = np.random.default_rng(seed)
    rel = np.linspace(0.05, 0.6, n_items)
    rng.shuffle(rel)
    theta = 1 / np.arange(1, k + 1)
    score_a = rel + rng.normal(0, 0.3, n_items)
    score_b = rel + rng.normal(0, 0.3, n_items)
    views, clicks = np.zeros((n_items, k)), np.zeros((n_items, k))
    for page in range(pages):
        score = score_a if page % 2 == 0 else score_b
        top = np.argsort(-(score + rng.normal(0, 0.1, n_items)))[:k]
        clicked = rng.random(k) < theta * rel[top]
        views[top, np.arange(k)] += 1
        clicks[top, np.arange(k)] += clicked
    return rel, theta, views, clicks


def fit_pbm(views, clicks, iters=500):
    n_items, k = views.shape
    th, r = np.full(k, 0.5), np.full(n_items, 0.3)
    nc = views - clicks
    for _ in range(iters):
        tr = np.outer(r, th)
        p_look = np.where(nc > 0, th[None, :] * (1 - r[:, None]) / (1 - tr), 0)
        p_like = np.where(nc > 0, r[:, None] * (1 - th[None, :]) / (1 - tr), 0)
        th = (clicks + nc * p_look).sum(0) / views.sum(0)
        with np.errstate(invalid="ignore"):
            r = np.nan_to_num((clicks + nc * p_like).sum(1) / views.sum(1), nan=0.0)
    return th / th[0], r * th[0]


def tau(a, b):
    return stats.kendalltau(a, b)[0]


def test_q20():
    taus, errs = [], []
    for seed in range(5):
        rel, theta, views, clicks = simulate(seed)
        seen = views.sum(1) > 0
        ctr = clicks.sum(1) / np.maximum(views.sum(1), 1)
        th, r = fit_pbm(views, clicks)
        taus.append((tau(ctr[seen], rel[seen]), tau(r[seen], rel[seen])))
        errs.append(np.abs(th - theta).max())
        if seed == 0:
            assert round(errs[0], 3) == 0.010 and [round(t, 2) for t in taus[0]] == [0.76, 0.94]
            best = set(np.argsort(-rel)[:5])
            assert len(best & set(np.argsort(-ctr)[:5])) == 3 and best == set(np.argsort(-r)[:5])
            worst = np.argmax(np.abs(ctr - rel))
            assert round(rel[worst], 2) == 0.57 and round(ctr[worst], 3) == 0.098 and 15_000 < views[worst].sum() < 16_000
            bad = np.argmax(np.abs(r - rel))
            assert views[bad].sum() == 4 and views[bad, 9] == 4 and clicks[bad].sum() == 0 and round(rel[bad], 2) == 0.08
    raw, fitted = zip(*taus, strict=True)
    assert round(min(raw), 2) == 0.67 and round(max(raw), 2) == 0.78
    assert round(min(fitted), 2) == 0.94 and round(max(fitted), 2) == 0.96 and round(max(errs), 3) == 0.022
