"""Every number printed in the answers to Book 20, chapter 24 (Planning and Imitation): search indices and targets by
hand, root noise and gating by exact distributions, cloning metrics, a tiny game searched to exact counts, planning
replays, virtual loss, a bootstrap ensemble and its planners, and a clone that copies its own previous action."""

import math

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression

NONNUMERIC = {}
C = math.sqrt(2)


def ucb(wins, visits, total):
    return wins / visits + C * math.sqrt(math.log(total) / visits)


def test_q1():
    idx = [ucb(6, 10, 30), ucb(5, 8, 30), ucb(7, 12, 30)]
    assert [round(v, 3) for v in idx] == [1.425, 1.547, 1.336] and int(np.argmax(idx)) == 1
    assert round(math.log(30), 3) == 3.401 and [round(C * math.sqrt(math.log(30) / n), 3) for n in (10, 8, 12)] == [0.825, 0.922, 0.753]
    assert round(ucb(5, 9, 31), 4) == 1.4291 and round(ucb(6, 10, 31), 4) == 1.4287 and ucb(5, 9, 31) > ucb(7, 12, 31)
    assert round(ucb(5, 10, 32), 3) == 1.333 and round(ucb(6, 10, 32), 3) == 1.433 and ucb(6, 10, 32) > ucb(7, 12, 32)
    assert int(np.argmax([6 / 10, 5 / 8, 7 / 12])) == 1


def puct(P, n, Q, c=1.5):
    P, n, Q = map(np.asarray, (P, n, Q))
    return Q + c * P * math.sqrt(n.sum()) / (1 + n)


def test_q2():
    idx = puct([0.5, 0.3, 0.2], [12, 6, 2], [0.1, 0.2, -0.1])
    assert [round(v, 3) for v in idx] == [0.358, 0.487, 0.347] and int(np.argmax(idx)) == 1
    wide = puct([0.5, 0.3, 0.2], [12, 6, 2], [0.1, 0.2, -0.1], c=5)
    assert [round(v, 2) for v in wide] == [0.96, 1.16, 1.39] and int(np.argmax(wide)) == 2


def target(counts, tau):
    x = np.asarray(counts, float) ** (1 / tau)
    return x / x.sum()


def entropy(p):
    return float(-(p * np.log(p)).sum())


def test_q3():
    v = [60, 30, 10]
    assert np.allclose(target(v, 1), [0.6, 0.3, 0.1])
    assert [round(x, 3) for x in target(v, 0.5)] == [0.783, 0.196, 0.022]
    assert [round(x, 3) for x in target(v, 0.25)] == [0.940, 0.059, 0.001] and f"{target(v, 0.25)[2]:.0e}" == "7e-04"
    assert round(target(v, 0.01)[0], 6) == 1
    assert round(entropy(target(v, 1)), 3) == 0.898 and round(entropy(target(v, 0.5)), 3) == 0.594


def test_q4():
    assert 1000 * 4 * 1000 * 4 / 1e6 == 16 and round(0.1 * 0.9 / 0.01**2) == 900 and round(900 * 4000 / 1e6, 1) == 3.6
    assert round(0.09 / 0.005**2) == 3600 and 10**6 * 4 * 10**6 == 4 * 10**12


def test_q5():
    mix = 0.75 * np.array([0.5, 0.3, 0.2]) + 0.25 / 3
    assert [round(v, 3) for v in mix] == [0.458, 0.308, 0.233]
    tail = stats.beta(0.3, 0.6).sf(0.5)
    assert round(tail, 3) == 0.312 and round(3 * tail, 3) == 0.936
    d = np.random.default_rng(0).dirichlet([0.3] * 3, 200_000)
    assert round((d.max(1) > 0.5).mean(), 3) == 0.937 and round(d.max(1).mean(), 2) == 0.77
    assert round(((0.15 + 0.25 * d[:, 2]) > (0.375 + 0.25 * d[:, 0])).mean(), 3) == 0.084
    big = np.random.default_rng(1).dirichlet([0.3] * 3, 2_000_000)
    assert abs(((0.15 + 0.25 * big[:, 2]) > (0.375 + 0.25 * big[:, 0])).mean() - 0.0832) < 0.0008
    assert round(stats.beta(10, 20).sf(0.5), 3) == 0.031 and round(3 * stats.beta(10, 20).sf(0.5), 2) == 0.09


def test_q6():
    assert round(400 * math.log10(0.55 / 0.45)) == 35 and round(400 * math.log10(0.6 / 0.4)) == 70
    assert math.isclose(1 / (1 + 10 ** (-400 * math.log10(0.55 / 0.45) / 400)), 0.55)
    passes = {p: stats.binom.sf(219, 400, p) for p in (0.5, 0.55, 0.6)}
    assert round(passes[0.5], 3) == 0.026 and round(passes[0.55], 2) == 0.52 and round(passes[0.6], 2) == 0.98
    assert math.sqrt(400 * 0.25) == 10


def test_q7():
    expert = np.array([0.7, 0.3])
    copy, sure = expert, np.array([0.99, 0.01])
    assert round(-(expert * np.log(copy)).sum(), 3) == 0.611 and round(-(expert * np.log(sure)).sum(), 3) == 1.389
    assert round(expert @ copy, 2) == 0.58 and round(expert @ sure, 3) == 0.696
    half = np.array([0.5, 0.5])
    assert round(-(half * np.log(half)).sum(), 3) == 0.693 and round(-(half * np.log(sure)).sum(), 2) == 2.31


def test_q8():
    labels = 10 * 20 * 500
    assert labels == 100_000 and round(labels * 0.5 / 3600, 1) == 13.9 and 0.5**3 == 0.125
    shares = [0.5**i for i in range(10)]
    assert round(sum(shares), 3) == 1.998 and round(np.mean(shares), 2) == 0.20


def test_q9():
    assert round(0.999**1000, 3) == 0.368 and f"{1 - 0.99 ** (1 / 1000):.3e}" == "1.005e-05"
    assert round(0.995**100, 3) == 0.606 and round(0.99**100, 3) == 0.366 and round(0.998**100, 3) == 0.819
    assert round(1 - 0.999**10, 2) == 0.01


def test_q10():
    z = stats.norm.ppf(0.8)
    top = stats.norm.pdf(z) / 0.2
    assert round(z, 3) == 0.842 and round(stats.norm.pdf(z), 3) == 0.280 and round(top, 2) == 1.40
    assert round(top / math.sqrt(2), 2) == 0.99 and round(1 - (top / math.sqrt(2)) / top, 2) == 0.29
    rng = np.random.default_rng(0)
    q = rng.standard_normal(1_000_000)
    r = q + rng.standard_normal(1_000_000)
    assert round(q[q > np.quantile(q, 0.8)].mean(), 3) == 1.401 and round(q[r > np.quantile(r, 0.8)].mean(), 3) == 0.993
    z5 = stats.norm.ppf(0.95)
    assert round(stats.norm.pdf(z5) / 0.05, 2) == 2.06 and round(stats.norm.pdf(z5) / 0.05 / math.sqrt(2), 2) == 1.46


LEAVES = {"a": [1, 1, 1, -1], "b": [0, 0], "c": [1, -1]}


def tiny_search(iterations):
    root_n = {k: 0 for k in LEAVES}
    root_w = {k: 0.0 for k in LEAVES}
    leaf_n = {k: [0] * len(v) for k, v in LEAVES.items()}
    leaf_w = {k: [0.0] * len(v) for k, v in LEAVES.items()}
    history = []
    for t in range(1, iterations + 1):
        untried = [k for k in LEAVES if root_n[k] == 0]
        move = untried[0] if untried else max(LEAVES, key=lambda k: ucb(root_w[k], root_n[k], t - 1))
        n = leaf_n[move]
        open_answers = [i for i in range(len(n)) if n[i] == 0]
        if open_answers:
            j = open_answers[0]
        else:
            j = max(range(len(n)), key=lambda i: ucb(-leaf_w[move][i], n[i], sum(n)))
        value = LEAVES[move][j]
        n[j] += 1
        leaf_w[move][j] += value
        root_n[move] += 1
        root_w[move] += value
        history.append(dict(root_n))
    means = {k: root_w[k] / root_n[k] for k in LEAVES}
    return root_n, means, history


def test_q11():
    expected = {
        20: ((7, 9, 4), (-0.14, 0, -0.5)),
        100: ((13, 79, 8), (-0.54, 0, -0.75)),
        1000: ((21, 964, 15), (-0.71, 0, -0.87)),
        10_000: ((37, 9942, 21), (-0.68, 0, -0.90)),
    }
    for iterations, (visits, means) in expected.items():
        n, m, _ = tiny_search(iterations)
        assert tuple(n[k] for k in "abc") == visits and tuple(round(m[k], 2) for k in "abc") == means
    _, _, history = tiny_search(10_000)
    assert next(i + 1 for i, h in enumerate(history) if h["b"] > max(h["a"], h["c"])) == 19
    assert [np.mean(LEAVES[k]) for k in "abc"] == [0.5, 0, 0] and [min(LEAVES[k]) for k in "abc"] == [-1, 0, -1]
    n, m, _ = tiny_search(1000)
    assert round(sum(n[k] * m[k] for k in "abc") / 1000, 3) == -0.028


def planning_updates(rng, length=10):
    values = np.zeros(length + 1)
    values[length - 1] = 1.0
    updates = 0
    while values[0] == 0:
        i = int(rng.integers(length))
        values[i] = 1.0 if i == length - 1 else values[i + 1]
        updates += 1
    return updates


def test_q12():
    assert 9 * 10 == 90 and round(math.sqrt(9 * 0.9 / 0.01), 1) == 28.5 and 19 * 20 == 380
    rng = np.random.default_rng(0)
    counts = np.array([planning_updates(rng) for _ in range(10_000)])
    assert round(counts.mean(), 1) == 90.1 and round(counts.std(), 1) == 28.4
    assert [round(v) for v in np.percentile(counts, [10, 90])] == [56, 128]
    values = np.zeros(11)
    values[9] = 1.0
    for i in range(8, -1, -1):
        values[i] = values[i + 1]
    assert values[0] == 1


def threads(virtual_loss, visit=True, k=8):
    P = np.array([0.5, 0.3, 0.2])
    n, W = np.array([12, 6, 2.0]), np.array([1.2, 1.2, -0.2])
    picks = ""
    for _ in range(k):
        a = int(np.argmax(W / n + 1.5 * P * math.sqrt(n.sum()) / (1 + n)))
        picks += "ABC"[a]
        n[a] += 1 if visit else 0
        W[a] -= virtual_loss
    return picks


def test_q13():
    assert threads(0, visit=False) == "BBBBBBBB" and threads(1) == "BACBAABA" and threads(3) == "BACABAAB"
    assert threads(0, visit=True) == "BBBCAABA" and threads(1).count("C") == 1 and threads(1)[2] == "C"
    assert round((1.2 - 1) / 7, 3) == 0.029 and round((1.2 - 1) / 7 + 1.5 * 0.3 * math.sqrt(21) / 8, 2) == 0.29
    assert round(0.1 + 1.5 * 0.5 * math.sqrt(21) / 13, 2) == 0.36


def ensemble(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, 40)
    y = np.sin(3 * x) + 0.1 * rng.standard_normal(40)
    grid = np.linspace(-3, 3, 6001)
    preds = []
    for _ in range(5):
        idx = rng.integers(0, 40, 40)
        preds.append(np.polyval(np.polyfit(x[idx], y[idx], 5), grid))
    preds = np.array(preds)
    return grid, preds.mean(0), preds.std(0)


def test_q14():
    grid, mu, sd = ensemble()

    def at(x):
        i = int(np.argmin(abs(grid - x)))
        return round(sd[i], 3), round(abs(mu[i] - math.sin(3 * x)), 3)

    assert at(0.0) == (0.032, 0.028) and at(0.9) == (0.035, 0.095)
    assert round(at(1.5)[0], 1) == 4.1 and round(at(1.5)[1], 1) == 4.5 and round(at(3.0)[0]) == 187 and round(at(3.0)[1]) == 332
    picks = {k: grid[int(np.argmax(mu - k * sd))] for k in (0, 1, 2, 3)}
    assert picks[0] == picks[1] == 3.0 and round(mu[-1]) == 333 and round(math.sin(9), 2) == 0.41
    assert round(picks[2], 3) == 0.537 and round(math.sin(3 * picks[2]), 3) == 0.999
    assert round(picks[3], 3) == 0.542 and round(math.sin(3 * picks[3]), 3) == 0.998 and round(math.pi / 6, 3) == 0.524
    # seed 0 is a favourable draw: over 500 seeds the penalised planners often still run to the edge
    inside, ratio = {2: 0, 3: 0}, []
    for seed in range(500):
        g, m, s = ensemble(seed)
        for k in inside:
            inside[k] += abs(g[int(np.argmax(m - k * s))]) <= 1
        ratio.append(s[-1] / abs(m[-1] - math.sin(9)))
    assert inside == {2: 200, 3: 313}
    assert [round(v, 2) for v in np.quantile(ratio, [0.1, 0.9])] == [0.18, 1.6]


Q_SWITCH, ETA = 0.05, 0.1


def episode(T, rng):
    s = np.zeros(T, int)
    s[0] = rng.integers(2)
    for t in range(1, T):
        s[t] = s[t - 1] ^ int(rng.random() < Q_SWITCH)
    return s, s ^ (rng.random(T) < ETA).astype(int)


def test_q15():
    switch = Q_SWITCH * (1 - ETA) / (Q_SWITCH * (1 - ETA) + (1 - Q_SWITCH) * ETA)
    assert round(Q_SWITCH * (1 - ETA), 3) == 0.045 and round((1 - Q_SWITCH) * ETA, 3) == 0.095 and round(switch, 3) == 0.321
    closed = np.mean([(1 + 0.9**t) / 2 for t in range(1, 100)])
    assert round(closed, 3) == 0.545 and round(0.5 + 0.5 * 9 * (1 - 0.9**99) / 99, 3) == 0.545
    assert round(np.mean([(1 + 0.9**t) / 2 for t in range(1000)]), 3) == 0.505
    rng = np.random.default_rng(0)
    X, Y = [], []
    for _ in range(200):
        s, o = episode(100, rng)
        X += [[o[t], s[t - 1]] for t in range(1, 100)]
        Y += list(s[1:])
    X, Y = np.array(X), np.array(Y)
    clone = LogisticRegression().fit(X, Y)
    assert [round(v, 2) for v in clone.coef_[0]] == [4.25, 5.79] and round(clone.intercept_[0], 2) == -5.02
    assert round(clone.score(X, Y), 3) == 0.950 and round(LogisticRegression().fit(X[:, :1], Y).score(X[:, :1], Y), 2) == 0.90
    assert (clone.predict([[0, 1], [1, 0], [1, 1], [0, 0]]) == [1, 0, 1, 0]).all()
    copy_acc, obs_acc, filter_acc = [], [], []
    for _ in range(500):
        s, o = episode(100, rng)
        a, ok = s[0], []
        for t in range(1, 100):
            a = int(clone.predict([[o[t], a]])[0])
            ok.append(a == s[t])
        copy_acc.append(np.mean(ok))
        obs_acc.append(np.mean(o[1:] == s[1:]))
        belief, hits = 0.5, []
        for t in range(100):
            prior = belief * (1 - Q_SWITCH) + (1 - belief) * Q_SWITCH if t else 0.5
            l1, l0 = (1 - ETA, ETA) if o[t] == 1 else (ETA, 1 - ETA)
            belief = prior * l1 / (prior * l1 + (1 - prior) * l0)
            if t:
                hits.append((belief > 0.5) == s[t])
        filter_acc.append(np.mean(hits))
    assert round(np.mean(copy_acc), 3) == 0.538 and round(np.mean(obs_acc), 2) == 0.90 and round(np.mean(filter_acc), 2) == 0.93
