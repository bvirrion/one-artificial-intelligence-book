"""Every number printed in the answers to Book 20, chapter 8 (Supervised Learning Basics), with scikit-learn checks."""

import math

import numpy as np
from scipy import special, stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, log_loss, mean_pinball_loss, roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score

NONNUMERIC = {}


def test_q1():
    y = np.r_[np.ones(60), np.zeros(940)]
    p = np.r_[np.ones(40), np.zeros(20), np.ones(10), np.zeros(930)]
    assert (y == p).mean() == 0.97
    assert math.isclose(f1_score(y, p), 0.8 * (2 / 3) * 2 / (0.8 + 2 / 3)) and round(f1_score(y, p), 3) == 0.727
    assert round(930 / 940, 3) == 0.989 and round(10 / 940, 3) == 0.011 and round((0.8 + 2 / 3) / 2, 3) == 0.733
    assert 940 / 1000 == 0.94


def test_q2():
    e = np.array([1, 1, 1, 1, 10.0])
    assert abs(e).mean() == 2.8 and round(math.sqrt((e**2).mean()), 2) == 4.56
    e[-1] = 20
    assert abs(e).mean() == 4.8 and round(math.sqrt((e**2).mean()), 2) == 8.99
    assert round(8.99 - 4.56, 2) == 4.43 and round((8.99 - 4.56) / 2.0, 1) == 2.2


def test_q3():
    o = 0.25 * math.exp(0.7)
    assert round(math.exp(0.7), 2) == 2.01 and round(o, 3) == 0.503 and round(o / (1 + o), 3) == 0.335
    assert round(math.exp(0.7) / (1 + math.exp(0.7)), 2) == 0.67
    o2 = (0.01 / 0.99) * math.exp(0.7)
    assert round(o2 / (1 + o2), 2) == 0.02


def test_q4():
    from sklearn.neighbors import KNeighborsClassifier  # noqa: PLC0415
    r = np.random.default_rng(0)
    x, y = r.standard_normal((60, 2)), r.integers(0, 2, 60)
    assert KNeighborsClassifier(1).fit(x, y).score(x, y) == 1.0
    pred = KNeighborsClassifier(60).fit(x, y).predict(r.standard_normal((20, 2)))
    assert (pred == np.bincount(y).argmax()).all()


def test_q5():
    assert 20 / 10 == 2 and 20 / 20 == 1 and round(2000 / 1010, 2) == 1.98 and 20 / 40 == 0.5
    r = np.random.default_rng(1)
    x = r.standard_normal(30)
    x *= math.sqrt(10 / (x @ x))
    y = 2 * x
    y += (20 - x @ y) / (x @ x) * x  # make sum x y exactly 20
    assert math.isclose(x @ y, 20)
    assert math.isclose(Ridge(alpha=10, fit_intercept=False).fit(x[:, None], y).coef_[0], 1.0)


def test_q6():
    y = [1, 1, 0, 0]
    a, b = [0.9, 0.6, 0.3, 0.2], [0.99, 0.51, 0.49, 0.01]
    assert round(log_loss(y, a), 3) == 0.299 and round(log_loss(y, b), 3) == 0.342
    assert round(-math.log(0.51), 3) == 0.673 and round(log_loss(y, [0.5] * 4), 3) == 0.693


def test_q7():
    assert 1 - 4 / 16 == 0.75
    r = np.random.default_rng(2)
    scores = []
    for _ in range(2000):
        tr, te = r.normal(0, 4, 50), r.normal(0, 4, 50)
        scores.append(1 - np.mean((te - tr.mean()) ** 2) / np.var(te))
    assert np.mean(scores) < 0


def test_q8():
    assert 5 * 800 == 4000 and 1000 // 5 == 200 and 1000 / 5 == 200


def test_q9():
    assert round(math.hypot(1000, 30), 1) == 1000.4
    assert 1000 / 20_000 == 0.05 and 30 / 10 == 3


def test_q10():
    y = [1, 1, 1, 0, 0, 0]
    s = [0.9, 0.7, 0.4, 0.8, 0.3, 0.2]
    assert math.isclose(roc_auc_score(y, s), 7 / 9)
    s2 = [0.9, 0.7, 0.8, 0.4, 0.3, 0.2]
    assert roc_auc_score(y, s2) == 1.0


def test_q11():
    for mu, bias, mse in ((1, -0.2, 0.104), (0.5, -0.1, 0.074)):
        assert math.isclose(-0.2 * mu, bias) and math.isclose(0.04 * mu**2 + 0.064, mse)
    assert round(math.sqrt(0.9), 3) == 0.949
    c = 1 / 1.1
    assert round(c, 2) == 0.91 and round((1 - c) ** 2 + c * c / 10, 3) == 0.091
    r = np.random.default_rng(3)
    xb = r.normal(0.5, 1, (200_000, 10)).mean(1)
    assert abs(np.mean((0.8 * xb - 0.5) ** 2) - 0.074) < 0.001


def test_q12():
    f = np.array([0.9, 0.8, 0.2])
    s = np.array([900, 90, 10])
    assert round(f.mean(), 3) == 0.633 and math.isclose(f @ s / 1000, 0.884) and math.isclose(f[:2].mean(), 0.85)
    y = np.r_[np.zeros(6), np.ones(6), 2 * np.ones(3)].astype(int)
    p = np.r_[np.zeros(5), 1, np.ones(5), 2, 2, 0, 1].astype(int)
    assert math.isclose(f1_score(y, p, average="micro"), (y == p).mean())


def test_q13():
    s = 10
    for lam, mse in ((0, 0.1), (1, 1 / 11), (10, 0.275)):
        bias, var = -lam / (s + lam), s / (s + lam) ** 2
        assert math.isclose(bias**2 + var, mse)
    grid = np.linspace(0, 5, 50_001)
    for sigma2, best in ((1, 1), (4, 4)):
        err = (grid**2 + sigma2 * s) / (s + grid) ** 2
        assert abs(grid[np.argmin(err)] - best) < 1e-3


def test_q14():
    assert 2**2 / 0.5**2 == 16
    r = np.random.default_rng(4)
    x = r.standard_normal((40, 3))
    y = x @ np.array([0.3, -0.2, 0.1]) + 2 * r.standard_normal(40)
    w = Ridge(alpha=16, fit_intercept=False).fit(x, y).coef_
    post = np.linalg.solve(x.T @ x / 4 + np.eye(3) / 0.25, x.T @ y / 4)
    assert np.allclose(w, post)
    # Laplace prior, scale b: -log posterior = |r|^2/(2 s2) + |w|_1/b, times 2 s2 gives lambda = 2 s2/b
    s2, b = 4.0, 0.5
    wv = np.array([0.3, -0.1, 0.2])
    nlp = ((y - x @ wv) ** 2).sum() / (2 * s2) + np.abs(wv).sum() / b
    assert math.isclose(2 * s2 * nlp, ((y - x @ wv) ** 2).sum() + 2 * s2 / b * np.abs(wv).sum())


def test_q15():
    r = np.random.default_rng(5)
    x = r.standard_normal(30)
    x *= math.sqrt(10 / (x @ x))
    y = 2 * x + r.standard_normal(30)
    y += (20 - x @ y) / (x @ x) * x
    xx = np.c_[x, x]
    w = Ridge(alpha=10, fit_intercept=False).fit(xx, y).coef_
    assert np.allclose(w, [20 / 30, 20 / 30]) and round(w.sum(), 2) == 1.33
    lam = 0.05
    obj = lambda a, b: ((y - xx @ np.array([a, b])) ** 2).sum() / (2 * 30) + lam * (abs(a) + abs(b))  # noqa: E731
    w2 = Lasso(alpha=lam, fit_intercept=False).fit(xx, y).coef_
    s = w2.sum()
    assert math.isclose(obj(s, 0), obj(s / 2, s / 2)) and math.isclose(obj(s, 0), obj(0.3 * s, 0.7 * s))
    one = Lasso(alpha=lam, fit_intercept=False).fit(x[:, None], y).coef_[0]
    assert math.isclose(s, one, rel_tol=1e-4)  # the combined lasso coefficient is the one-copy coefficient


def test_q16():
    mm = 2e4 / (1e7 + 10) * 1000
    km = 0.02 / (1e-5 + 10) / 1000
    assert round(mm, 6) == 1.999998 and round(km * 1e6, 1) == 2.0
    assert round(2e4 / (1e7 + 10) * 1e3, 6) == 1.999998


def test_q17():
    sig = lambda z: 1 / (1 + math.exp(-z))  # noqa: E731
    assert 0.5 * 0.5 * 0.5 == 0.125 and round(0.05 * 0.95 * 0.5, 3) == 0.024
    assert round(sig(0) - sig(-0.5), 3) == 0.122
    z = math.log(0.05 / 0.95)
    assert round(sig(z - 0.5), 3) == 0.031 and round(math.exp(-0.5), 2) == 0.61


def test_q18():
    ratio = 0.02 / 0.98
    o = 1.5 * ratio
    assert round(ratio, 4) == 0.0204 and round(o, 4) == 0.0306 and round(o / (1 + o), 4) == 0.0297
    assert round(math.log(ratio), 2) == -3.89
    r = np.random.default_rng(6)
    n = 400_000
    y = r.random(n) < 0.02
    x = r.normal(np.where(y, 1.5, 0.0), 1.0)[:, None]
    keep = np.r_[np.flatnonzero(y), r.choice(np.flatnonzero(~y), y.sum(), replace=False)]
    m = LogisticRegression().fit(x[keep], y[keep])
    p = m.predict_proba(x)[:, 1]
    odds = p / (1 - p) * ratio
    corrected = odds / (1 + odds)
    hi = corrected > 0.1
    assert abs(corrected[hi].mean() - y[hi].mean()) < 0.01


def test_q19():
    r = np.random.default_rng(7)
    y = r.random(400_000) < 0.005
    s = r.random(y.size)
    assert abs(roc_auc_score(y, s) - 0.5) < 0.01 and abs(average_precision_score(y, s) - 0.005) < 0.001
    assert round(0.12 / 0.005) == 24


def test_q20():
    p = 1 / 51
    assert round(p, 4) == 0.0196 and math.isclose(1 - p, 50 * p)
    r = np.random.default_rng(8)
    prob = r.beta(0.3, 8, 200_000)
    y = r.random(prob.size) < prob
    cost = lambda t: (50 * (y & (prob <= t))).sum() + ((~y) & (prob > t)).sum()  # noqa: E731
    grid = np.linspace(0.0, 0.1, 201)
    best = grid[np.argmin([cost(t) for t in grid])]
    assert abs(best - 1 / 51) < 0.006


def test_q21():
    v = np.arange(1, 11, dtype=float)
    assert v.mean() == 5.5 and np.median(v) == 5.5
    grid = np.linspace(0, 11, 1101)
    pin = np.array([mean_pinball_loss(v, np.full(10, c), alpha=0.9) for c in grid])
    flat = grid[np.isclose(pin, pin.min())]
    assert math.isclose(flat.min(), 9) and math.isclose(flat.max(), 10) and math.isclose(pin.min(), 0.45)
    mae = np.array([np.abs(v - c).mean() for c in grid])
    flat = grid[np.isclose(mae, mae.min())]
    assert math.isclose(flat.min(), 5) and math.isclose(flat.max(), 6)


def test_q22():
    x = np.zeros((100, 1))
    y = np.r_[np.ones(50), np.zeros(50)].astype(int)
    assert cross_val_score(DummyClassifier(strategy="most_frequent"), x, y, cv=LeaveOneOut()).mean() == 0
    assert cross_val_score(DummyClassifier(strategy="most_frequent"), x, y, cv=StratifiedKFold(2)).mean() == 0.5
    h = stats.hypergeom(100, 50, 20)
    expect = sum(h.pmf(k) * min(k, 20 - k) / 20 for k in range(21))
    assert round(expect, 2) == 0.42
    # the inverted rule predicts the minority class of its training data: perfect under leave-one-out
    loo_inverted = np.mean([1 - y[np.arange(100) != i].mean().round() == y[i] for i in range(100)])
    assert loo_inverted == 1.0


def test_q23():
    p0 = special.comb(490, 100, exact=True) / special.comb(500, 100, exact=True)
    assert round(p0, 3) == 0.105 and round(0.8**10, 3) == 0.107
    r = np.random.default_rng(9)
    hits = 0
    for _ in range(40_000):
        folds = (r.permutation(500) < 10).reshape(5, 100).sum(1)
        hits += (folds == 0).any()
    assert abs(hits / 40_000 - 0.47) < 0.01
    assert round(math.sqrt(0.25 / 10), 2) == 0.16


def test_q24():
    x = np.array([0.81, 0.84, 0.79, 0.86, 0.80])
    assert math.isclose(x.mean(), 0.82) and round(x.std(ddof=1), 4) == 0.0292 and round(x.std(ddof=1) / math.sqrt(5), 3) == 0.013
    assert math.isclose(((x - 0.82) ** 2).sum(), 0.0034)
    assert round(math.sqrt(0.82 * 0.18 / 170), 3) == 0.029


def test_q25():
    h, s2 = 0.01, 0.25

    def risk(k):
        return s2 / k + (h * h * (k * k - 1) / 12) ** 2

    ks = np.arange(1, 401, 2)
    best = ks[np.argmin([risk(k) for k in ks])]
    assert best == 61 and round(risk(61), 4) == 0.0051 and risk(1) == 0.25
    assert round((36 * s2 / h**4) ** 0.2) == 62
    x0, m = 0.5, 30
    pts = x0 + h * np.arange(-m, m + 1)
    assert math.isclose(np.mean(pts**2) - x0**2, h * h * (61**2 - 1) / 12)
    r = np.random.default_rng(10)
    est = (pts**2 + 0.5 * r.standard_normal((50_000, 61))).mean(1)
    assert abs(np.mean((est - x0**2) ** 2) - risk(61)) < 2e-4


def test_q26():
    ols = np.array([3.0, 0.4, -1.2])
    soft = np.sign(ols) * np.maximum(np.abs(ols) - 0.5, 0)
    assert np.allclose(soft, [2.5, 0, -0.7])
    r = np.random.default_rng(11)
    q, _ = np.linalg.qr(r.standard_normal((50, 3)))
    y = q @ ols + 0.0
    resid = r.standard_normal(50)
    resid -= q @ (q.T @ resid)
    y = y + resid
    w = Lasso(alpha=0.5 / 50, fit_intercept=False, tol=1e-12, max_iter=100_000).fit(q, y).coef_
    assert np.allclose(w, soft, atol=1e-6)
    refit = np.linalg.lstsq(q[:, [0, 2]], y, rcond=None)[0]
    assert np.allclose(refit, [3, -1.2])


def test_q27():
    r = np.random.default_rng(12)
    p = r.beta(0.6, 1.6, 400_000)
    y = r.random(p.size) < p
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    k = np.arange(1, p.size + 1)
    f1 = 2 * tp / (k + y.sum())
    i = np.argmax(f1)
    assert abs(p[order][i] - f1[i] / 2) < 0.01
    a, b, q = 30.0, 100.0, 0.4
    assert ((2 * (a + q) / (b + 1)) > 2 * a / b) == (q > a / b)


def test_q28():
    assert math.isclose(2 * 0.1 * 0.9, 0.18) and 2 * 0.5 * 0.5 == 0.5
    r = np.random.default_rng(13)
    eta = r.random(200_000)
    yn, yt = r.random(eta.size) < eta, r.random(eta.size) < eta
    assert abs((yn != yt).mean() - np.mean(2 * eta * (1 - eta))) < 0.005
    assert np.all(2 * eta * (1 - eta) <= 2 * np.minimum(eta, 1 - eta) + 1e-15)


def test_q29():
    n, p = 100, 20
    assert math.isclose(1 - p / n, 0.8) and round(1 + p / (n - p - 1), 2) == 1.25
    r = np.random.default_rng(14)
    tr, te = [], []
    for _ in range(3000):
        x = r.standard_normal((n, p))
        w = r.standard_normal(p)
        y = x @ w + r.standard_normal(n)
        wh = np.linalg.lstsq(x, y, rcond=None)[0]
        tr.append(np.mean((y - x @ wh) ** 2))
        x0 = r.standard_normal((50, p))
        te.append(np.mean((x0 @ w + r.standard_normal(50) - x0 @ wh) ** 2))
    assert abs(np.mean(tr) - 0.8) < 0.01 and abs(np.mean(te) - 1.2532) < 0.02


def test_q30():
    assert 0.5 / 0.8 == 0.625
    r = np.random.default_rng(15)
    x = r.standard_normal((30, 4))
    y = x @ np.array([1.0, -1, 0.5, 0]) + r.standard_normal(30)
    lam = 2.0
    a = np.linalg.inv(x.T @ x + lam * np.eye(4))
    h = np.einsum("ij,jk,ik->i", x, a, x)
    e = y - x @ (a @ x.T @ y)
    loo = []
    for i in range(30):
        m = np.arange(30) != i
        wi = np.linalg.solve(x[m].T @ x[m] + lam * np.eye(4), x[m].T @ y[m])
        loo.append(y[i] - x[i] @ wi)
    assert np.allclose(loo, e / (1 - h))
    assert np.trace(x @ a @ x.T) < 4
