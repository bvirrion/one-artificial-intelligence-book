"""Every number printed in the answers to Book 20, chapter 29 (Timed Test 1): coin patterns, naive Bayes, Poisson
counts, variance estimators, an impossible correlation matrix, a line fitted by hand, a perceptron run, mean
imputation, a product-of-weights saddle, ReLU constructions, training compute, beam search, reward offsets, action
repeat and the fixed points of three one-step targets on logged data."""

import math

import numpy as np
from scipy import stats

NONNUMERIC = {}


def wait_for(pattern, rng, trials=200_000):
    total = 0
    for _ in range(trials):
        seen = ""
        while not seen.endswith(pattern):
            seen += "H" if rng.random() < 0.5 else "T"
        total += len(seen)
    return total / trials


def race(p1, p2, rng, trials=100_000):
    wins = 0
    for _ in range(trials):
        seen = ""
        while not (seen.endswith(p1) or seen.endswith(p2)):
            seen += "H" if rng.random() < 0.5 else "T"
        wins += seen.endswith(p1)
    return wins / trials


def test_q1():
    rng = np.random.default_rng(0)
    assert abs(wait_for("HH", rng, 50_000) - 6) < 0.1 and abs(wait_for("HT", rng, 50_000) - 4) < 0.05
    assert abs(race("HH", "HT", rng) - 0.5) < 0.01 and abs(race("HH", "TH", rng) - 0.25) < 0.01
    e0 = np.linalg.solve([[0.5, -0.5], [-0.5, 1.0]], [1.0, 1.0])[0]  # e0 = 1 + e1/2 + e0/2, e1 = 1 + e0/2
    assert abs(e0 - 6) < 1e-12
    assert abs(wait_for("HHH", rng, 20_000) - 14) < 0.4


def test_q2():
    s, h = 0.4, 0.6
    free = s * 0.5 / (s * 0.5 + h * 0.1)
    both = s * 0.5 * 0.1 / (s * 0.5 * 0.1 + h * 0.1 * 0.3)
    twice = s * 0.25 / (s * 0.25 + h * 0.01)
    assert round(free, 3) == 0.769 and round(both, 3) == 0.526 and round(twice, 3) == 0.943
    assert round(s * 0.5 * 0.1, 3) == 0.02 and round(h * 0.1 * 0.3, 3) == 0.018
    odds2 = (s / h) * 25 / 3  # the bug in the two-word message
    assert round(odds2, 2) == 5.56 and round(odds2 / (1 + odds2), 3) == 0.847
    assert round((s / h) * 5 / 3, 2) == 1.11 and round((s / h) * 25, 1) == 16.7 and round((s / h) * 5, 2) == 3.33


def test_q3():
    assert round(stats.poisson.pmf(2, 3), 3) == 0.224 and round(1 - math.exp(-1), 3) == 0.632
    assert round(math.exp(-1), 3) == 0.368
    assert stats.gamma(5, scale=20).mean() == 100 and round(stats.gamma(5, scale=20).std(), 1) == 44.7
    assert round(math.sqrt(30), 2) == 5.48 and round((39.5 - 30) / math.sqrt(30), 2) == 1.73
    assert round(stats.norm.sf((39.5 - 30) / math.sqrt(30)), 3) == 0.041 and round(stats.poisson.sf(39, 30), 3) == 0.046
    assert round(math.sqrt(3), 2) == 1.73


def test_q4():
    d = np.array([2, 4, 4, 4, 5, 5, 7, 9.0])
    assert d.mean() == 5 and ((d - 5) ** 2).sum() == 32
    assert d.var() == 4 and round(d.var(ddof=1), 3) == 4.571
    rng = np.random.default_rng(1)
    x = rng.standard_normal((200_000, 8))
    assert abs(x.var(axis=1).mean() - 7 / 8) < 0.005
    mse_n = ((x.var(axis=1) - 1) ** 2).mean()
    mse_n1 = ((x.var(axis=1, ddof=1) - 1) ** 2).mean()
    assert mse_n < mse_n1 and x.std(axis=1, ddof=1).mean() < 1


def test_q5():
    c = np.array([[1, 0.8, 0], [0.8, 1, 0.8], [0, 0.8, 1]])
    assert round(np.linalg.det(c), 2) == -0.28
    ev = np.linalg.eigvalsh(c)
    assert [round(v, 3) for v in ev] == [-0.131, 1.0, 2.131]
    v = np.array([1, -math.sqrt(2), 1]) / 2
    assert abs(v @ c @ v - ev[0]) < 1e-12
    lo, hi = 0.64 - 0.36, 0.64 + 0.36
    assert round(lo, 2) == 0.28 and round(hi, 2) == 1.0 and round(2 * 0.64 - 1, 2) == 0.28
    for r13, ok in ((0.27, False), (0.29, True), (0.0, False)):
        c[0, 2] = c[2, 0] = r13
        assert (np.linalg.eigvalsh(c).min() >= 0) == ok


def test_q6():
    x = np.array([0, 1, 2, 3.0])
    y = np.array([1, 3, 2, 6.0])
    slope, icept = np.polyfit(x, y, 1)
    res = y - (slope * x + icept)
    assert round(slope, 6) == 1.4 and round(icept, 6) == 0.9
    assert [round(r, 6) for r in res] == [0.1, 0.7, -1.7, 0.9] and abs(res.sum()) < 1e-12
    sse = res @ res
    assert round(sse, 6) == 4.2 and round(1 - sse / 14, 6) == 0.7
    se = math.sqrt(sse / 2 / 5)
    assert round(se, 3) == 0.648 and round(slope / se, 2) == 2.16 and round(stats.t.ppf(0.975, 2), 2) == 4.30


def test_q7():
    pts = np.array([[2, 2], [1, 3], [0, 0], [-1, 1.0]])
    lab = np.array([1, 1, -1, -1])
    w, b, ups = np.zeros(2), 0.0, []
    for _ in range(10):
        mist = 0
        for i, (p, t) in enumerate(zip(pts, lab, strict=True)):
            if t * (w @ p + b) <= 0:
                w, b = w + t * p, b + t
                ups.append(i)
                mist += 1
        if mist == 0:
            break
    assert ups == [0, 2, 3] and list(w) == [3, 1] and b == -1
    assert [int(w @ p + b) for p in pts] == [7, 5, -1, -3]
    aug = np.hstack([pts, np.ones((4, 1))])
    r = np.linalg.norm(aug, axis=1).max()
    u = np.array([1, 1, -2]) / math.sqrt(6)
    margins = lab * (aug @ u)
    assert round(r**2, 6) == 11 and np.allclose(margins, 2 / math.sqrt(6)) and round(2 / math.sqrt(6), 3) == 0.816
    assert round((r / margins.min()) ** 2, 6) == 16.5


def test_q8():
    rng = np.random.default_rng(0)
    n, rho = 100_000, 0.5
    x = rng.standard_normal(n)
    y = rho * x + math.sqrt(1 - rho**2) * rng.standard_normal(n)
    miss = rng.random(n) < 0.2
    xi = x.copy()
    xi[miss] = x[~miss].mean()
    assert round(xi.var(), 3) == 0.797 and round(np.corrcoef(xi, y)[0, 1], 3) == 0.447
    assert round(np.polyfit(xi, y, 1)[0], 3) == 0.501 and round(np.polyfit(y, xi, 1)[0], 3) == 0.398
    assert round(math.sqrt(0.8), 3) == 0.894 and round(0.5 * math.sqrt(0.8), 3) == 0.447
    # the slope's reported standard error is slightly too large, not too small
    slopes, reported = [], []
    for _ in range(500):
        x = rng.standard_normal(2000)
        y = rho * x + math.sqrt(1 - rho**2) * rng.standard_normal(2000)
        xi = np.where(rng.random(2000) < 0.2, np.nan, x)
        xi[np.isnan(xi)] = np.nanmean(xi)
        b, res = np.linalg.lstsq(np.column_stack([np.ones(2000), xi]), y, rcond=None)[:2]
        slopes.append(b[1])
        reported.append(math.sqrt(res[0] / 1998 / ((xi - xi.mean()) ** 2).sum()))
    assert np.std(slopes) < np.mean(reported) and abs(np.mean(reported) - math.sqrt(1 / 2000)) < 3e-4
    assert abs(np.std(slopes) - math.sqrt(0.9375 / 2000)) < 1.5e-3


def run_product(a, b, lr=0.1):
    t = 0
    while a * b < 0.5 and t < 10_000:
        g = a * b - 1
        a, b = a - lr * g * b, b - lr * g * a
        t += 1
    return t


def test_q9():
    assert run_product(0.0, 0.0) == 10_000
    assert run_product(0.1, 0.0) == 31 and run_product(0.1, 0.1) == 24 and run_product(0.001, 0.001) == 72
    hess = np.array([[0.0, -1.0], [-1.0, 0.0]])
    assert list(np.linalg.eigvalsh(hess)) == [-1.0, 1.0]
    cont = [0.5 * math.log((1 - u * u) / (u * u)) / 0.1 for u in (0.1, 0.001)]
    assert [round(c) for c in cont] == [23, 69] and round(cont[1] - cont[0]) == 46 and 72 - 24 == 48


def relu(z):
    return np.maximum(z, 0)


def test_q10():
    x = np.linspace(-3, 5, 801)
    tent = relu(x) - 2 * relu(x - 1) + relu(x - 2)
    assert np.allclose(tent, np.clip(1 - abs(x - 1), 0, None))
    rng = np.random.default_rng(0)
    a, b, c, d = rng.normal(0, 3, (4, 10_000))

    def mx(p, q):
        return relu(p - q) + relu(q) - relu(-q)

    assert np.allclose(mx(a, b), np.maximum(a, b)) and mx(-3.0, -1.0) == -1
    assert np.allclose(mx(mx(a, b), mx(c, d)), np.max([a, b, c, d], axis=0))
    assert 3 * (4 - 1) == 9 and 2 * 3 == 6


def test_q11():
    n, d = 1e8, 2e9
    flops = 6 * n * d
    rate = 1e14 * 0.4
    assert flops == 1.2e18 and rate == 4e13 and flops / rate == 3e4 and round(3e4 / 3600, 1) == 8.3
    assert round(d / (flops / rate), -2) == 66_700 and round(rate / (6 * n)) == 66_667
    assert 4 * 4 * n / 1e9 == 1.6 and 2 + 2 + 4 + 4 + 4 == 16


def test_q12():
    first = {"A": 0.5, "B": 0.4, "C": 0.1}
    best_next = {"A": 0.4, "B": 0.9, "C": 1.0}
    greedy = max(first, key=first.get)
    assert greedy == "A" and round(first["A"] * best_next["A"], 6) == 0.2
    beam = sorted(first, key=first.get, reverse=True)[:2]
    scores = {k: first[k] * best_next[k] for k in beam}
    assert beam == ["A", "B"] and round(max(scores.values()), 6) == 0.36
    assert max(first[k] * best_next[k] for k in first) == scores["B"] and round(first["C"] * best_next["C"], 6) == 0.1
    assert -2 > -3 and -3 / 6 > -2 / 2


def test_q13():
    g = 0.9
    walk, wait = -(1 + g + g * g), -1 / (1 - g)
    assert round(walk, 2) == -2.71 and round(wait, 6) == -10
    for c, walks in ((0.0, True), (0.9, True), (2.0, False)):
        r = c - 1
        mixes = [r * (1 - g ** (k + 3)) / (1 - g) for k in range(200)] + [r / (1 - g)]
        assert (int(np.argmax(mixes)) == 0) == walks
    assert round(1 * (1 + g + g * g), 2) == 2.71 and round(1 / (1 - g), 6) == 10


def test_q14():
    g = 0.99**4
    assert round(g, 3) == 0.961 and round(g, 4) == 0.9606
    assert round(math.log(0.5) / math.log(0.99), 1) == 69.0 and round(math.log(0.5) / math.log(g), 1) == 17.2
    assert round(4 / (1 - 0.99)) == 400 and round(1 / (1 - 0.99)) == 100
    block = sum(0.99**k for k in range(4))
    assert round(block, 3) == 3.940 and [round(0.99**k, 3) for k in range(4)] == [1, 0.99, 0.98, 0.97]
    assert 1 - 0.99**3 < 0.03


def logged(p_pay, rng, n=100_000):
    q_next = np.zeros(2)
    counts = np.zeros(2)
    sarsa = q_learn = exp_sarsa = 0.0
    target = np.array([0.95, 0.05])
    for t in range(1, n + 1):
        a = 0 if rng.random() < p_pay else 1
        counts[a] += 1
        q_next[a] += (float(a == 0) - q_next[a]) / counts[a]
        sarsa += (q_next[a] - sarsa) / t
        q_learn += (q_next.max() - q_learn) / t
        exp_sarsa += (target @ q_next - exp_sarsa) / t
    return sarsa, q_learn, exp_sarsa


def test_q15():
    rng = np.random.default_rng(0)
    sarsa, q_learn, exp_sarsa = logged(0.2, rng)
    assert abs(sarsa - 0.2) < 0.01 and abs(q_learn - 1) < 1e-3 and abs(exp_sarsa - 0.95) < 1e-3
    assert logged(0.0, rng, 10_000) == (0.0, 0.0, 0.0)
    assert abs(logged(0.5, rng)[0] - 0.5) < 0.01 and round(0.9 + 0.1 / 2, 6) == 0.95
