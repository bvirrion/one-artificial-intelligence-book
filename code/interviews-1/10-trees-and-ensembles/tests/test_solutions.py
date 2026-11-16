"""Every number printed in the answers to Book 20, chapter 10 (Trees and Ensembles): hand splits, then library runs."""

import itertools
import math

import numpy as np
import pytest
from sklearn.ensemble import BaggingRegressor, GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

NONNUMERIC = {}


def gini(c):
    p = np.asarray(c, float) / np.sum(c)
    return 1 - (p**2).sum()


def ent(c):
    p = np.asarray(c, float) / np.sum(c)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def test_q1():
    assert gini([30, 10]) == 0.375 and round(ent([30, 10]), 3) == 0.811 and math.isclose(gini([1, 1, 1]), 2 / 3)


def test_q2():
    assert gini([20, 20]) - 0.5 * gini([15, 5]) - 0.5 * gini([5, 15]) == 0.125
    assert round(0.5 - 0.75 * gini([20, 10]), 3) == 0.167
    x = np.r_[np.zeros(20), np.ones(20)][:, None]
    y = np.r_[np.ones(15), np.zeros(5), np.ones(5), np.zeros(15)]
    t = DecisionTreeClassifier(max_depth=1).fit(x, y)
    imp = t.tree_.impurity
    assert math.isclose(imp[0] - 0.5 * imp[1] - 0.5 * imp[2], 0.125)


def test_q3():
    y = np.array([1, 2, 3, 10, 11, 12.0])
    sse = lambda v: ((v - v.mean()) ** 2).sum()  # noqa: E731
    costs = [sse(y[:k]) + sse(y[k:]) for k in range(1, 6)]
    assert sse(y) == 125.5 and min(costs) == 4 and int(np.argmin(costs)) == 2 and costs[1] == 50.5
    t = DecisionTreeRegressor(max_depth=1).fit(np.arange(6)[:, None], y)
    assert t.tree_.threshold[0] == 2.5
    ab = lambda v: np.abs(v - np.median(v)).sum()  # noqa: E731
    assert ab(y[:3]) == 2 and ab(y[3:]) == 2


def test_q4():
    assert round((1 - 1 / 1000) ** 1000, 4) == 0.3677 and round(math.exp(-1), 4) == 0.3679
    r = np.random.default_rng(0)
    counts = np.array([np.bincount(r.integers(0, 1000, 1000), minlength=1000) for _ in range(500)])
    assert abs((counts == 0).mean() - 0.3677) < 0.003 and abs((counts == 2).mean() - math.exp(-1) / 2) < 0.003


def test_q5():
    assert round(math.log(0.01) / math.log(0.9), 1) == 43.7 and round(0.9**43, 4) == 0.0108 and round(0.9**44, 4) == 0.0097


def test_q6():
    a = 0.5 * math.log(0.8 / 0.2)
    assert math.isclose(a, math.log(2)) and math.isclose(math.exp(a), 2)
    for eps in (0.2, 0.1, 0.35):
        al = 0.5 * math.log((1 - eps) / eps)
        assert math.isclose(eps * math.exp(al) / (eps * math.exp(al) + (1 - eps) * math.exp(-al)), 0.5)
    assert round(0.4 / 1.2, 3) == 0.333
    m1 = math.log(0.8 / 0.2)
    assert math.isclose(m1, 2 * a) and math.isclose(0.2 * math.exp(m1) / (0.2 * math.exp(m1) + 0.8), 0.5)


def test_q7():
    assert round(12 / 21, 3) == 0.571 and 12 / 20 == 0.6 and round(0.5 * 144 / 21, 2) == 3.43


def test_q8():
    assert math.isclose(0.6 + 0.4 / 200, 0.602) and round(0.3 * 1.3 + 0.7 * 1.3 / 200, 3) == 0.395
    assert math.ceil(0.91 / (0.01 * 0.39)) == 234
    r = np.random.default_rng(1)
    cov = 1.3 * (0.3 * np.ones((200, 200)) + 0.7 * np.eye(200))
    draws = r.multivariate_normal(np.zeros(200), cov, size=20_000).mean(1)
    assert abs(draws.var() - 0.39455) < 0.01


def test_q9():
    gl, hl, gr, hr, lam, gam = -8, 10, 6, 12, 1, 0.5
    inner = gl**2 / (hl + lam) + gr**2 / (hr + lam) - (gl + gr) ** 2 / (hl + hr + lam)
    assert round(inner, 3) == 8.413 and round(0.5 * inner - gam, 3) == 3.707
    assert round(0.5 * (gl**2 / (hl + lam) + gr**2 / (hr + lam)), 2) == 4.29 and round(0.5 * inner, 2) == 4.21


def test_q10():
    p = 0.2
    g, h = p - 1, p * (1 - p)
    assert math.isclose(g, -0.8) and math.isclose(h, 0.16)
    assert round(-10 * g / (10 * h + 1), 2) == 3.08 and math.isclose(-10 * g / (10 * h), 5)
    f = math.log(0.25) + 5
    assert round(f, 2) == 3.61 and round(1 / (1 + math.exp(-f)), 2) == 0.97
    assert round(5 / 3.5, 2) == 1.43
    # scikit-learn's classic boosting sets the leaf by the Newton step too, not by the gradient 0.8
    xs, ys = np.r_[np.zeros(10), np.ones(40)].reshape(-1, 1), np.r_[np.ones(10), np.zeros(40)]
    gb = GradientBoostingClassifier(n_estimators=1, learning_rate=1, max_depth=1).fit(xs, ys)
    assert math.isclose(gb.decision_function([[0.0]])[0], math.log(0.25) + 5, rel_tol=1e-9)


def test_q10_against_xgboost():
    xgb = pytest.importorskip("xgboost")
    x = np.zeros((10, 1))
    y = np.ones(10)
    params = {"objective": "binary:logistic", "base_score": 0.2, "eta": 1.0, "lambda": 1.0, "max_depth": 1,
              "min_child_weight": 0, "tree_method": "exact", "nthread": 1}
    booster = xgb.train(params, xgb.DMatrix(x, label=y), num_boost_round=1)
    margin = booster.predict(xgb.DMatrix(x), output_margin=True)[0]
    assert abs(margin - (math.log(0.25) + 8 / 2.6)) < 1e-4


def perm_sim():
    r = np.random.default_rng(0)
    n = 2000
    x1 = r.standard_normal(n)
    x2 = x1 + 0.05 * r.standard_normal(n)
    x3 = r.standard_normal(n)
    y = x1 + 0.5 * r.standard_normal(n)
    out = []
    for x in (np.c_[x1, x3], np.c_[x1, x2, x3]):
        m = RandomForestRegressor(200, random_state=0, n_jobs=1, min_samples_leaf=5).fit(x[:1500], y[:1500])
        pi = permutation_importance(m, x[1500:], y[1500:], n_repeats=10, random_state=0)
        out.append((pi.importances_mean, m.feature_importances_))
    return out


def test_q11():
    (pa, _), (pb, ib) = perm_sim()
    assert round(pa[0], 2) == 1.67
    assert round(pb[0], 2) == 0.63 and round(pb[1], 2) == 0.23 and pb[0] + pb[1] < 0.6 * pa[0]
    assert round(ib[0], 2) == 0.57 and round(ib[1], 2) == 0.39


def shapley(v, n):
    phi = np.zeros(n)
    for perm in itertools.permutations(range(n)):
        s = frozenset()
        for j in perm:
            phi[j] += v(s | {j}) - v(s)
            s = s | {j}
    return phi / math.factorial(n)


def test_q12():
    x, mean = np.array([2.0, 1.0]), np.array([1.0, 0.0])
    w = np.array([3.0, 2.0])
    v = lambda s: sum(w[j] * (x[j] if j in s else mean[j]) for j in range(2))  # noqa: E731
    assert np.allclose(shapley(v, 2), [3, 2]) and v({0, 1}) - v(frozenset()) == 5
    for xg, expect in (((1, 1), 0.5), ((1, -1), -0.5)):
        vg = lambda s, xg=xg: (xg[0] if 0 in s else 0) * (xg[1] if 1 in s else 0)  # noqa: E731
        assert np.allclose(shapley(vg, 2), [expect, expect])


def test_q13():
    assert round((1 - math.exp(-1)) ** 10, 4) == 0.0102 and round(0.632**10, 3) == 0.010
    assert round(100 * math.exp(-1), 1) == 36.8 and round(math.sqrt(100 * math.exp(-1) * (1 - math.exp(-1))), 1) == 4.8
    r = np.random.default_rng(2)
    inbag = np.array([np.bincount(r.integers(0, 2000, 2000), minlength=2000) > 0 for _ in range(10)])
    assert abs(inbag.all(0).mean() - 0.0102) < 0.006
    inbag100 = np.array([np.bincount(r.integers(0, 2000, 2000), minlength=2000) > 0 for _ in range(100)])
    assert abs((~inbag100).sum(0).mean() - 36.8) < 0.5


def test_q14():
    r = np.array([-3, -1, 0, 2, 10.0])
    assert r.mean() == 1.6 and np.median(r) == 0
    grid = np.linspace(-5, 12, 17_001)
    assert math.isclose(grid[np.argmin([np.abs(r - c).sum() for c in grid])], 0, abs_tol=1e-9)


def test_q15():
    r = np.random.default_rng(3)
    x = r.uniform(-1, 1, (4000, 2))
    y = (np.sign(x[:, 0]) == np.sign(x[:, 1])).astype(int)
    stumps = GradientBoostingClassifier(n_estimators=200, max_depth=1, random_state=0).fit(x[:3000], y[:3000])
    depth2 = DecisionTreeClassifier(max_depth=2).fit(np.r_[x[:3000], [[0.5, 0.5]]], np.r_[y[:3000], 1])
    assert abs(stumps.score(x[3000:], y[3000:]) - 0.5) < 0.05
    manual = (np.where(x[3000:, 0] > 0, x[3000:, 1] > 0, x[3000:, 1] <= 0)).astype(int)
    assert (manual == y[3000:]).all()
    assert depth2.get_depth() <= 2
    both = ((x[:, 0] > 0) & (x[:, 1] > 0)).astype(int)
    assert abs((both == y).mean() - 0.75) < 0.02


def test_q16():
    assert 2**19 - 1 == 524_287
    r = np.random.default_rng(4)
    k = 10
    level = r.integers(0, k, 400)
    y = (r.random(400) < r.random(k)[level]).astype(float)
    means = np.array([y[level == j].mean() for j in range(k)])
    counts = np.array([(level == j).sum() for j in range(k)])

    def cost(left):
        m = np.isin(level, list(left))
        return sum(((y[s] - y[s].mean()) ** 2).sum() for s in (m, ~m) if s.any())

    best = min(cost(set(c)) for n in range(1, k) for c in itertools.combinations(range(k), n))
    order = np.argsort(means)
    sorted_best = min(cost(set(order[:i])) for i in range(1, k))
    assert math.isclose(best, sorted_best) and counts.sum() == 400


def test_q17():
    assert (10 + 10) / 80 == (20 + 0) / 80 == 0.25
    a = 0.5 * gini([30, 10]) + 0.5 * gini([10, 30])
    b = 0.75 * gini([40, 20]) + 0.25 * gini([0, 20])
    assert a == 0.375 and round(b, 3) == 0.333 and math.isclose(gini([40, 20]), 4 / 9)
    assert round(0.5 * ent([30, 10]) + 0.5 * ent([10, 30]), 3) == 0.811 and round(0.75 * ent([40, 20]), 3) == 0.689


def bias_sim():
    imp = []
    for s in range(5):
        r = np.random.default_rng(s)
        n = 2000
        b = r.integers(0, 2, n)
        noise = r.standard_normal(n)
        y = (r.random(n) < np.where(b == 1, 0.65, 0.35)).astype(int)
        x = np.c_[b, noise]
        m = RandomForestClassifier(200, random_state=s, n_jobs=1).fit(x[:1000], y[:1000])
        pi = permutation_importance(m, x[1000:], y[1000:], n_repeats=5, random_state=s)
        imp.append([*m.feature_importances_, *pi.importances_mean, m.score(x[1000:], y[1000:])])
    return np.mean(imp, 0)


def test_q18():
    imp = bias_sim()
    assert round(imp[1], 1) == 0.9 and round(imp[2], 2) == 0.04 and round(imp[3], 3) == -0.005
    assert round(imp[4], 2) == 0.54


def test_q19():
    def f(x1, x2):
        return 10.0 * (x1 > 0) * (x2 > 0)

    x = (1, 1)
    vals = {}
    for s in (frozenset(), frozenset({0}), frozenset({1}), frozenset({0, 1})):
        grid = [(x[0] if 0 in s else a, x[1] if 1 in s else b) for a in (-1, 1) for b in (-1, 1)]
        vals[s] = np.mean([f(*g) for g in grid])
    phi = shapley(lambda s: vals[frozenset(s)], 2)
    assert np.allclose(phi, [3.75, 3.75]) and math.isclose(phi.sum(), 7.5)
    x = (1, -1)
    for s in list(vals):
        grid = [(x[0] if 0 in s else a, x[1] if 1 in s else b) for a in (-1, 1) for b in (-1, 1)]
        vals[s] = np.mean([f(*g) for g in grid])
    assert np.allclose(shapley(lambda s: vals[frozenset(s)], 2), [1.25, -3.75])


def test_q19_against_shap():
    shap = pytest.importorskip("shap")
    r = np.random.default_rng(5)
    x = r.choice([-1.0, 1.0], (4000, 2))
    y = 10.0 * (x[:, 0] > 0) * (x[:, 1] > 0)
    t = DecisionTreeRegressor(max_depth=2).fit(x, y)
    background = np.array([[a, b] for a in (-1.0, 1.0) for b in (-1.0, 1.0)])
    ex = shap.TreeExplainer(t, data=background, feature_perturbation="interventional")
    assert np.allclose(ex.shap_values(np.array([[1.0, 1.0]]))[0], [3.75, 3.75], atol=1e-6)


def test_q20():
    assert round(1 - 0.95**100, 3) == 0.994 and round(1 - 0.999**100, 3) == 0.095
    r = np.random.default_rng(6)
    q, _ = np.linalg.qr(r.standard_normal((20, 20)))
    s = np.linspace(0.01, 0.5, 20)
    smoother = q @ np.diag(s) @ q.T
    y = r.standard_normal(20)
    fit = np.zeros(20)
    for _ in range(100):
        fit += 0.1 * smoother @ (y - fit)
    share = (q.T @ fit) / (q.T @ y)
    assert np.allclose(share, 1 - (1 - 0.1 * s) ** 100)


def test_q21():
    f, seq = 0.0, []
    for _ in range(3):
        p = 1 / (1 + math.exp(-f))
        f -= (p - 0.2) / (p * (1 - p))
        seq.append(f)
    target = math.log(0.25)
    assert seq[0] == -1.2 and round(seq[1], 4) == -1.3769 and round(seq[2], 5) == -1.38627
    errs = [abs(v - target) for v in seq]
    assert round(errs[0], 2) == 0.19 and round(errs[1], 4) == 0.0094 and round(errs[2] * 1e6) == 26
    assert 0.2 < errs[1] / errs[0] ** 2 < 0.35 and 0.2 < errs[2] / errs[1] ** 2 < 0.35
    p = 1 / (1 + math.exp(1.2))
    assert round(p, 4) == 0.2315 and round(p - 0.2, 4) == 0.0315 and round(p * (1 - p), 3) == 0.178


def bag_sim(make, bag, seed):
    r = np.random.default_rng(seed)
    x = r.uniform(-1, 1, (200, 1))
    y = np.sin(3 * x[:, 0]) + 0.3 * r.standard_normal(200)
    xt = np.linspace(-1, 1, 400)[:, None]
    m = BaggingRegressor(make(), n_estimators=100, random_state=seed, n_jobs=1) if bag else make()
    m.fit(x, y)
    return np.mean((m.predict(xt) - np.sin(3 * xt[:, 0])) ** 2)


def test_q22():
    tree = [np.mean([bag_sim(DecisionTreeRegressor, b, s) for s in range(10)]) for b in (False, True)]
    lin = [np.mean([bag_sim(LinearRegression, b, s) for s in range(10)]) for b in (False, True)]
    assert round(tree[0], 3) == 0.090 and round(tree[1], 3) == 0.042
    assert round(lin[0], 3) == 0.169 and abs(lin[0] - lin[1]) < 0.001


def test_q23():
    x = np.linspace(0, 1, 100_001)
    edges = np.linspace(0, 1, 51)
    leaf = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 49)
    pred = (edges[leaf] + edges[leaf + 1]) / 2
    assert math.isclose(np.abs(pred - x).max(), 0.01, rel_tol=1e-6)
    assert 2**5 < 50 <= 2**6
    t = DecisionTreeRegressor(max_depth=6).fit(x[:, None], x)
    assert t.predict([[2.0]])[0] == t.predict([[1.0]])[0] < 1.0
    assert math.isclose(pred[-1], 0.99)


def test_q24():
    g, h = -0.99, 0.0099
    assert math.isclose(-5 * g / (5 * h), 100) and round(-5 * g / (5 * h + 1), 2) == 4.72
    assert math.isclose(5 * h, 0.0495)
    assert math.isclose(2.5 / 1.25, 2) and round(2.5 / 2.25, 2) == 1.11


def test_q25():
    n = 100
    single = 1 / n + (n - 1) / n**2
    assert round(single, 4) == 0.0199 and round((1 / n) / single, 4) == 0.5025 and math.isclose((1 / n) / single, n / (2 * n - 1))
    r = np.random.default_rng(7)
    samples = r.standard_normal((4000, n))
    b1 = np.array([s[r.integers(0, n, n)].mean() for s in samples])
    b2 = np.array([s[r.integers(0, n, n)].mean() for s in samples])
    assert abs(b1.var() - single) < 0.0012 and abs(np.corrcoef(b1, b2)[0, 1] - 0.5025) < 0.04
    bag = np.array([np.mean([s[r.integers(0, n, n)].mean() for _ in range(50)]) for s in samples[:1500]])
    assert abs(bag.var() - (1 / n + (n - 1) / (n**2 * 50))) < 0.001
