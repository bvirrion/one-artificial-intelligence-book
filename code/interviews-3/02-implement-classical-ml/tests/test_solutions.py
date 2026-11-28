"""Book 22, chapter 2 (Implement Classical Machine Learning): every printed answer meets a second route.

Each function is checked against a brute force, an exact small case, or scikit-learn (an oracle in the tests
only, never in a printed answer), and the classic wrong version, written inline as `wrong_*`, is shown to fail
the same check. Question numbers appear here only as test_q<N>. No test asserts a timing.
"""

import io
import math
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import iv_adaboost  # noqa: E402
import iv_assign  # noqa: E402
import iv_auc_rank  # noqa: E402
import iv_bernoulli_nb  # noqa: E402
import iv_boost_stumps  # noqa: E402
import iv_bootstrap  # noqa: E402
import iv_clean_table  # noqa: E402
import iv_empty_cluster  # noqa: E402
import iv_fit_line  # noqa: E402
import iv_gauss_nb  # noqa: E402
import iv_gini  # noqa: E402
import iv_group_kfold  # noqa: E402
import iv_kmeans_full  # noqa: E402
import iv_kmeanspp  # noqa: E402
import iv_knn  # noqa: E402
import iv_lasso_cd  # noqa: E402
import iv_lloyd  # noqa: E402
import iv_load_table  # noqa: E402
import iv_logloss  # noqa: E402
import iv_logreg_gd  # noqa: E402
import iv_minibatch_km  # noqa: E402
import iv_nb_counts  # noqa: E402
import iv_nb_online  # noqa: E402
import iv_nb_predict  # noqa: E402
import iv_newton_logreg  # noqa: E402
import iv_oob  # noqa: E402
import iv_pca_svd  # noqa: E402
import iv_pipeline_round  # noqa: E402
import iv_power_pca  # noqa: E402
import iv_qr_fit  # noqa: E402
import iv_reg_tree  # noqa: E402
import iv_ridge  # noqa: E402
import iv_sigmoid  # noqa: E402
import iv_silhouette  # noqa: E402
import iv_softmax_reg  # noqa: E402
import iv_split_scan  # noqa: E402
import iv_sse_split  # noqa: E402
import iv_stratified  # noqa: E402
import iv_tree_clf  # noqa: E402
import iv_tree_predict  # noqa: E402
import iv_update  # noqa: E402

NONNUMERIC = {}


def patched(name, old, new):
    """A copy of module `name` with one text replaced: the classic wrong version."""
    import types

    src = (Path(__file__).resolve().parents[1] / "python" / f"{name}.py").read_text()
    assert src.count(old) == 1
    mod = types.ModuleType(name + "_mutant")
    exec(compile(src.replace(old, new), name, "exec"), mod.__dict__)
    return mod


def rng(seed=0):
    return np.random.default_rng(seed)


def blobs(n_per, centres, scale=0.3, seed=0):
    g = rng(seed)
    centres = np.asarray(centres, dtype=float)
    X = np.concatenate([c + scale * g.normal(size=(n_per, centres.shape[1])) for c in centres])
    return X, np.repeat(np.arange(len(centres)), n_per)


def f32(a):
    """Values a float32 can hold exactly: scikit-learn's trees store X as float32."""
    return np.asarray(a, dtype=np.float32).astype(np.float64)


# ------------------------------------------------------------------------------------------- one star
def test_q1():
    g = rng(1)
    X, C = g.normal(size=(500, 7)), g.normal(size=(9, 7))
    labels, d2 = iv_assign.assign(X, C)
    brute = np.array([min(range(9), key=lambda j: ((x - C[j]) ** 2).sum()) for x in X])
    assert (labels == brute).all()
    assert np.allclose(d2, ((X - C[labels]) ** 2).sum(1))
    # dropping |x|^2 changes no argmin; dropping |c|^2 does
    no_x = (-2 * X @ C.T + (C * C).sum(1)).argmin(1)
    assert (no_x == brute).all()
    wrong = ((X * X).sum(1)[:, None] - 2 * X @ C.T).argmin(1)
    assert (wrong != brute).any()
    # the broadcast form needs n*k*d floats: 10^6 * 100 * 64 * 8 bytes = 51.2 GB; the expansion n*k
    assert 10**6 * 100 * 64 * 8 / 1e9 == 51.2 and 10**6 * 100 * 8 / 1e9 == 0.8


def test_q2():
    X = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 10.0]])
    C_old = np.array([[1.0, 0.0], [10.0, 10.0], [50.0, 50.0]])
    C, counts = iv_update.update(X, np.array([0, 0, 1]), C_old)
    assert counts.tolist() == [2, 1, 0]
    assert C.tolist() == [[1.0, 0.0], [10.0, 10.0], [50.0, 50.0]]
    # the one-liner gives NaN, with a warning, for the empty cluster
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        naive = np.array([X[np.array([0, 0, 1]) == j].mean(0) for j in range(3)])
    assert np.isnan(naive[2]).all() and any(issubclass(x.category, RuntimeWarning) for x in w)
    g = rng(2)
    X = g.normal(size=(300, 4))
    lab = g.integers(0, 6, size=300)
    C, counts = iv_update.update(X, lab, np.zeros((6, 4)))
    for j in range(6):
        assert np.allclose(C[j], X[lab == j].mean(0))
    # wrong: fancy-index += drops repeated labels
    sums = np.zeros((6, 4))
    sums[lab] += X
    assert not np.allclose(sums / counts[:, None], C)


def test_q3():
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 3.0, 5.0, 8.0])
    b, w = iv_fit_line.fit_linear(x, y)
    assert math.isclose(b, 0.8, abs_tol=1e-12) and math.isclose(w[0], 2.3, abs_tol=1e-12)
    from sklearn.linear_model import LinearRegression

    m = LinearRegression().fit(x, y)
    assert math.isclose(m.intercept_, b, abs_tol=1e-12) and np.allclose(m.coef_, w)
    assert np.allclose(iv_fit_line.predict_linear(b, w, x), [0.8, 3.1, 5.4, 7.7])
    # wrong: no column of ones forces the line through the origin
    w0, *_ = np.linalg.lstsq(x, y, rcond=None)
    assert w0[0] == pytest.approx(37 / 14) and round(w0[0], 1) == 2.6
    # residual sum of squares of the fit: 0.2^2 + 0.1^2 + 0.4^2 + 0.3^2 = 0.30
    assert math.isclose(((y - iv_fit_line.predict_linear(b, w, x)) ** 2).sum(), 0.3, abs_tol=1e-12)


def test_q4():
    z = np.array([-1000.0, -40.0, 0.0, 40.0, 1000.0])
    with np.errstate(over="raise", invalid="raise", divide="raise"):  # numpy's default ignores underflow
        s = iv_sigmoid.sigmoid(z)
        with pytest.raises(FloatingPointError):
            1.0 / (1.0 + np.exp(-z))  # textbook form overflows at -1000
        with pytest.raises(FloatingPointError):  # np.where evaluates both branches
            np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))
    assert s[2] == 0.5 and s[0] == 0.0 and s[4] == 1.0
    from scipy.special import expit

    zz = np.linspace(-50, 50, 1001)
    assert np.allclose(iv_sigmoid.sigmoid(zz), expit(zz), rtol=1e-15, atol=0)
    # 1 - p loses digits for a large logit; sigmoid(-z) keeps them
    near = iv_sigmoid.sigmoid(-30.4)
    assert abs((1 - iv_sigmoid.sigmoid(30.4)) / near - 1) > 1e-3
    assert near == pytest.approx(expit(-30.4), rel=1e-15)
    assert iv_sigmoid.sigmoid(-40.0) == pytest.approx(4.248354255291589e-18, rel=1e-12)


def test_q5():
    assert iv_logloss.log_loss_logits([40.0], [0]) == pytest.approx(40.0, rel=1e-15)
    assert iv_logloss.log_loss_logits([0.0], [1]) == pytest.approx(math.log(2))
    p = 1 / (1 + np.exp(-40.0))
    assert p == 1.0  # 1 - 4.2e-18 rounds to 1 in float64
    with np.errstate(divide="ignore"):
        assert np.log(1 - p) == -np.inf  # the naive loss is infinite
    from sklearn.metrics import log_loss

    g = rng(5)
    z = g.normal(scale=3, size=200)
    y = g.integers(0, 2, size=200)
    assert iv_logloss.log_loss_logits(z, y) == pytest.approx(log_loss(y, 1 / (1 + np.exp(-z))), rel=1e-12)
    # gradient against central differences
    grad = iv_logloss.log_loss_grad(z, y)
    h = 1e-6
    for i in range(5):
        e = np.zeros_like(z)
        e[i] = h
        num = (iv_logloss.log_loss_logits(z + e, y) - iv_logloss.log_loss_logits(z - e, y)) / (2 * h)
        assert num == pytest.approx(grad[i], rel=1e-6)


def test_q6():
    y = np.array([0, 0, 0, 1, 1, 2])
    assert iv_gini.gini(y) == pytest.approx(22 / 36)
    left, right = np.array([0, 0, 0, 1]), np.array([1, 2])
    exact = (4 * (1 - Fraction(9 + 1, 16)) + 2 * (1 - Fraction(1 + 1, 4))) / 6
    assert exact == Fraction(5, 12)
    assert iv_gini.split_gini(left, right) == pytest.approx(5 / 12)
    wrong = (iv_gini.gini(left) + iv_gini.gini(right)) / 2
    assert wrong == pytest.approx(0.4375) and wrong != pytest.approx(5 / 12)
    assert iv_gini.split_gini(np.array([], dtype=int), y) == pytest.approx(22 / 36)
    assert iv_gini.gini(np.array([], dtype=int)) == 0.0


def test_q7():
    g = rng(7)
    shares = []
    for _ in range(2000):
        idx, oob = iv_bootstrap.bootstrap(1000, g)
        assert not oob[idx].any() and oob.sum() == 1000 - len(np.unique(idx))
        shares.append(oob.mean())
    expected = (1 - 1 / 1000) ** 1000
    assert expected == pytest.approx(0.36770, abs=5e-6)
    assert abs(np.mean(shares) - expected) < 0.002
    # wrong: without replacement every row is drawn and nothing is out of bag
    idx = g.choice(1000, size=1000, replace=False)
    assert len(np.unique(idx)) == 1000


def test_q8():
    from sklearn.naive_bayes import MultinomialNB

    g = rng(8)
    X = g.poisson(0.7, size=(60, 12))
    y = g.integers(0, 3, size=60)
    classes, log_prior, log_lik = iv_nb_counts.nb_fit(X, y, alpha=1.0)
    m = MultinomialNB(alpha=1.0).fit(X, y)
    assert np.allclose(log_lik, m.feature_log_prob_) and np.allclose(log_prior, m.class_log_prior_)
    assert np.allclose(np.exp(log_lik).sum(1), 1.0)
    # wrong: alpha in the denominator instead of alpha * V; rows no longer sum to 1
    counts = np.stack([X[y == c].sum(0) for c in classes])
    wrong = np.log(counts + 1.0) - np.log(counts.sum(1, keepdims=True) + 1.0)
    assert not np.allclose(np.exp(wrong).sum(1), 1.0)


def test_q9():
    g = rng(9)
    Xtr, ytr = g.normal(size=(200, 3)), g.integers(0, 4, size=200)
    Xq = g.normal(size=(100, 3))
    got = iv_knn.knn_predict(Xtr, ytr, Xq, 4)
    for q, lab in zip(Xq, got, strict=True):
        order = np.argsort(((Xtr - q) ** 2).sum(1))[:4]
        votes = np.bincount(ytr[order], minlength=4)
        tied = np.flatnonzero(votes == votes.max())
        want = next(int(ytr[i]) for i in order if ytr[i] in tied)  # nearest tied label
        assert lab == want
    # a tie: neighbours at distance 1, 2, 3, 4 with labels 1, 0, 0, 1
    Xtr2 = np.array([[1.0], [2.0], [3.0], [4.0]])
    ytr2 = np.array([1, 0, 0, 1])
    assert iv_knn.knn_predict(Xtr2, ytr2, np.array([[0.0]]), 4)[0] == 1
    assert np.bincount(ytr2).argmax() == 0  # the plain majority rule says 0


CSV = """id,signup,plan,monthly_fee,visits
1,2026-01-03,basic,"1,200",14
2,2026-01-05,pro,n/a,?
3,,basic,950,7
"""


def test_q10():
    df, missing = iv_load_table.load_accounts(io.StringIO(CSV))
    assert str(df["signup"].dtype).startswith("datetime64")
    assert df["monthly_fee"].dtype == np.float64 and df["monthly_fee"].tolist()[0] == 1200.0
    assert str(df["visits"].dtype) == "Int64" and df["visits"].tolist()[0] == 14
    assert str(df["plan"].dtype) == "category"
    assert missing.to_dict() == {"id": 0, "signup": 1, "plan": 0, "monthly_fee": 1, "visits": 1}
    # wrong: defaults read the fee and the visits as text and count no missing visit
    raw = pd.read_csv(io.StringIO(CSV))
    assert raw["monthly_fee"].dtype == object and raw["visits"].dtype == object
    assert raw["visits"].isna().sum() == 0
    # without Int64 an integer column with a gap becomes float
    plain = pd.read_csv(io.StringIO(CSV), na_values=["?", "n/a"], thousands=",")
    assert plain["visits"].dtype == np.float64


# ------------------------------------------------------------------------------------------- two stars
def test_q11():
    X, _ = blobs(50, [[0, 0], [20, 0], [0, 20]], scale=0.5, seed=11)
    g = rng(11)
    one_per_blob = 0
    for _ in range(300):
        C, idx = iv_kmeanspp.kmeanspp(X, 3, g)
        assert np.array_equal(C, X[idx])
        one_per_blob += len(set((idx // 50).tolist())) == 3
    assert one_per_blob >= 297
    # uniform seeding puts two seeds in one blob about 7 times in 9
    uni = sum(len(set((g.choice(150, 3) // 50).tolist())) == 3 for _ in range(300))
    assert uni < 100
    # the second seed follows the D^2 law exactly: compare frequencies on 5 points
    P = np.array([[0.0], [1.0], [2.0], [4.0], [8.0]])
    counts = np.zeros(5)
    for _ in range(20000):
        _, idx = iv_kmeanspp.kmeanspp(P, 2, g)
        if idx[0] == 0:
            counts[idx[1]] += 1
    law = (P[:, 0] ** 2) / (P[:, 0] ** 2).sum()
    assert np.abs(counts / counts.sum() - law).max() < 0.02
    # fewer distinct points than k: no division by zero
    C, idx = iv_kmeanspp.kmeanspp(np.ones((4, 2)), 3, g)
    assert C.shape == (3, 2)


def test_q12():
    from sklearn.cluster import KMeans

    X, _ = blobs(60, [[0, 0], [3, 0], [0, 3], [3, 3]], scale=0.9, seed=12)
    g = rng(12)
    for _ in range(5):
        C0 = X[g.choice(len(X), 4, replace=False)]
        labels, C, inertia, it = iv_lloyd.lloyd(X, C0)
        km = KMeans(4, init=C0, n_init=1, algorithm="lloyd", tol=0.0).fit(X)
        assert (labels == km.labels_).all() and np.allclose(C, km.cluster_centers_)
        assert inertia == pytest.approx(km.inertia_, rel=1e-9)
        # a fixed point: C is the mean of its clusters and they are C's partition
        assert (iv_assign.assign(X, C)[0] == labels).all()
        assert np.allclose(iv_update.update(X, labels, C)[0], C)
    # inertia never rises from one iteration to the next
    C = X[:4].copy()
    last = np.inf
    for _ in range(30):
        labels, d2 = iv_assign.assign(X, C)
        assert d2.sum() <= last + 1e-9
        C, _ = iv_update.update(X, labels, C)
        last = ((X - C[labels]) ** 2).sum()

    # wrong: the new labels overwrite the old ones before the comparison, which is then always true
    def wrong(X, C, max_iter=300):
        labels, d2 = iv_assign.assign(X, C)
        for it in range(1, max_iter + 1):
            C, _ = iv_update.update(X, labels, C)
            new, d2 = iv_assign.assign(X, C)
            labels = new
            if np.array_equal(new, labels):
                return labels, C, d2.sum(), it
        return labels, C, d2.sum(), max_iter

    assert wrong(X, X[:4].copy())[3] == 1 and iv_lloyd.lloyd(X, X[:4].copy())[3] > 1
    assert wrong(X, X[:4].copy())[2] > iv_lloyd.lloyd(X, X[:4].copy())[2]


def test_q13():
    X, _ = blobs(30, [[0, 0], [6, 0], [0, 6]], scale=0.4, seed=13)
    C0 = np.array([[0.0, 0.0], [3.0, 3.0], [100.0, 100.0]])  # the third centre wins no point
    labels, d2 = iv_assign.assign(X, C0)
    assert np.bincount(labels, minlength=3)[2] == 0
    # without a fix, the far centre stays empty for ever
    stuck = iv_lloyd.lloyd(X, C0)
    assert np.bincount(stuck[0], minlength=3)[2] == 0

    def lloyd_fixed(X, C):
        for _ in range(100):
            labels, d2 = iv_assign.assign(X, C)
            labels, C, d2 = iv_empty_cluster.fill_empty(X, labels, C, d2)
            C, _ = iv_update.update(X, labels, C)
        return iv_assign.assign(X, C)

    lab2, d22 = lloyd_fixed(X, C0)
    assert (np.bincount(lab2, minlength=3) > 0).all()
    assert d22.sum() < 0.5 * stuck[2]
    # two empty centres take two different points, the two worst ones
    C1 = np.array([[3.0, 3.0], [100.0, 100.0], [-100.0, 0.0]])
    labels, d2 = iv_assign.assign(X, C1)
    lab3, C3, d3 = iv_empty_cluster.fill_empty(X, labels, C1, d2)
    worst = set(np.argsort(d2)[-2:].tolist())
    assert {int(i) for i in np.flatnonzero(lab3 != labels)} == worst
    assert not np.array_equal(C3[1], C3[2])
    # moving a point never raises the inertia: its distance becomes 0
    assert d3.sum() < d2.sum()


def test_q14():
    from sklearn.linear_model import Ridge

    g = rng(14)
    X = g.normal(size=(80, 5)) + 3.0
    y = X @ g.normal(size=5) + 7.0 + g.normal(size=80)
    for lam in (0.0, 0.5, 10.0):
        b, w = iv_ridge.fit_ridge(X, y, lam)
        m = Ridge(alpha=lam).fit(X, y)
        assert np.allclose(w, m.coef_, atol=1e-10) and b == pytest.approx(m.intercept_, abs=1e-9)
    # wrong: the column of ones is penalised too, which pulls b towards 0
    A = np.column_stack([np.ones(80), X])
    A2 = np.vstack([A, np.sqrt(10.0) * np.eye(6)])
    coef, *_ = np.linalg.lstsq(A2, np.concatenate([y, np.zeros(6)]), rcond=None)
    b, w = iv_ridge.fit_ridge(X, y, 10.0)
    assert abs(coef[0] - b) > 0.5
    # and with the penalised intercept the fit depends on where the origin of y is
    coef2, *_ = np.linalg.lstsq(A2, np.concatenate([y + 100, np.zeros(6)]), rcond=None)
    assert not np.allclose(coef2[1:], coef[1:])
    b2, w2 = iv_ridge.fit_ridge(X, y + 100, 10.0)
    assert np.allclose(w2, w) and b2 == pytest.approx(b + 100)


def logistic_data(n=300, d=3, seed=0, sep=1.0):
    g = rng(seed)
    X = g.normal(size=(n, d))
    p = 1 / (1 + np.exp(-(sep * X @ np.arange(1, d + 1) * 0.7 - 0.4)))
    return X, (g.random(n) < p).astype(float)


def test_q15():
    from sklearn.linear_model import LogisticRegression

    X, y = logistic_data(seed=15)
    lam = 0.1
    w, b, steps = iv_logreg_gd.fit_logreg_gd(X, y, lam)
    assert steps < 20_000
    m = LogisticRegression(C=1 / (lam * len(y)), tol=1e-12, max_iter=10_000).fit(X, y)
    assert np.allclose(w, m.coef_[0], atol=1e-6) and b == pytest.approx(m.intercept_[0], abs=1e-6)

    # wrong: penalising b as well gives another optimum
    def wrong(X, y, lam, lr=0.5, steps=20_000):
        w, b = np.zeros(X.shape[1]), 0.0
        for _ in range(steps):
            r = iv_sigmoid.sigmoid(X @ w + b) - y
            w -= lr * (X.T @ r / len(y) + lam * w)
            b -= lr * (r.mean() + lam * b)
        return w, b

    ww, bw = wrong(X, y, lam, steps=3000)
    assert abs(bw - m.intercept_[0]) > 1e-3


def test_q16():
    g = rng(16)
    A = np.column_stack([np.ones(50), g.normal(size=(50, 3))])
    y = g.normal(size=50)
    assert np.allclose(iv_qr_fit.fit_qr(A, y), np.linalg.lstsq(A, y, rcond=None)[0], atol=1e-12)
    dup = np.column_stack([A, A[:, 1]])
    with pytest.raises(np.linalg.LinAlgError):
        iv_qr_fit.fit_qr(dup, y)
    # lstsq returns the minimum-norm answer: the weight splits evenly over the twin columns
    x = np.linalg.lstsq(dup, y, rcond=None)[0]
    full = np.linalg.lstsq(A, y, rcond=None)[0]
    assert x[1] == pytest.approx(full[1] / 2) and x[4] == pytest.approx(full[1] / 2)
    # conditioning: the normal equations square it
    u = np.linspace(0, 1, 50)
    B = np.column_stack([np.ones(50), u, u + 1e-5 * rng(160).normal(size=50)])
    c1, c2 = np.linalg.cond(B), np.linalg.cond(B.T @ B)
    assert 1.7e5 < c1 < 1.9e5 and c2 == pytest.approx(c1**2, rel=1e-3)
    true = np.array([1.0, 2.0, 3.0])
    t = B @ true
    err_qr = np.abs(iv_qr_fit.fit_qr(B, t, rtol=1e-14) - true).max()
    err_ne = np.abs(np.linalg.solve(B.T @ B, B.T @ t) - true).max()
    assert err_qr < 1e-10 and err_ne > 1e-7


def brute_split(x, y, n_classes, min_leaf=1):
    best = (np.inf, None)
    u = np.unique(x)
    for a, b in zip(u[:-1], u[1:], strict=True):
        t = (a + b) / 2
        L, R = y[x <= t], y[x > t]
        if len(L) >= min_leaf and len(R) >= min_leaf:
            s = iv_gini.split_gini(L, R)
            if s < best[0] - 1e-12:
                best = (s, t)
    return best


def test_q17():
    g = rng(17)
    for _ in range(200):
        n = int(g.integers(2, 40))
        x = g.integers(0, 8, size=n).astype(float)  # many ties
        y = g.integers(0, 3, size=n)
        leaf = int(g.integers(1, 4))
        got = iv_split_scan.best_split(x, y, 3, leaf)
        want = brute_split(x, y, 3, leaf)
        if want[1] is None:
            assert got is None
        else:  # equal impurities may round apart: check the value, and that got's cut makes it
            t = got[0]
            assert got[1] == pytest.approx(want[0], abs=1e-12)
            assert iv_gini.split_gini(y[x <= t], y[x > t]) == pytest.approx(want[0], abs=1e-12)
            assert min((x <= t).sum(), (x > t).sum()) >= leaf
    # wrong: without the tie mask the scan reports a split no threshold can make
    x = np.array([1.0, 1.0, 2.0])
    y = np.array([0, 1, 1])
    assert iv_split_scan.best_split(x, y, 2) == (1.5, pytest.approx(1 / 3))
    order = np.argsort(x, kind="stable")
    ys = y[order]
    first = iv_gini.split_gini(ys[:1], ys[1:])  # cut between the two 1.0s
    assert first == 0.0  # pure on both sides, and impossible
    assert iv_split_scan.best_split(np.array([5.0, 5.0]), np.array([0, 1]), 2) is None


def test_q18():
    from sklearn.tree import DecisionTreeClassifier

    g = rng(18)
    X = f32(g.normal(size=(300, 4)))
    y = (X[:, 0] + X[:, 1] ** 2 > 0.5).astype(int)
    t = DecisionTreeClassifier(max_depth=6, random_state=0).fit(X, y).tree_
    value = t.value[:, 0, :]
    Xq = f32(g.normal(size=(500, 4)))
    got = iv_tree_predict.tree_predict(Xq, t.feature, t.threshold, t.children_left, t.children_right, value)
    want = t.predict(Xq.astype(np.float32))
    assert np.allclose(got, want)
    # a hand-made tree, and rows exactly on its thresholds: <= sends them left
    feature, threshold = np.array([0, 1, -2, -2, -2]), np.array([0.5, 2.0, 0, 0, 0])
    left, right = np.array([1, 2, -1, -1, -1]), np.array([4, 3, -1, -1, -1])
    leaf = np.array([0.0, 0.0, 10.0, 20.0, 30.0])
    Xh = np.array([[0.5, 2.0], [0.5, 2.5], [0.6, 0.0], [0.0, 0.0]])
    assert iv_tree_predict.tree_predict(Xh, feature, threshold, left, right, leaf).tolist() == [10, 20, 30, 10]

    def wrong(X, feature, threshold, left, right, value):
        node = np.zeros(len(X), dtype=np.intp)
        for _ in range(64):
            j = node
            inner = left[j] != -1
            go = X[np.arange(len(X)), np.maximum(feature[j], 0)] < threshold[j]
            node = np.where(inner, np.where(go, left[j], right[j]), node)
        return value[node]

    assert wrong(Xh, feature, threshold, left, right, leaf).tolist() == [30, 30, 30, 10]


def nn1_fit(X, y):
    return X, y


def nn1_predict(model, Q):
    X, y = model
    return y[((Q[:, None, :] - X[None]) ** 2).sum(2).argmin(1)]


def test_q19():
    g = rng(19)
    X = g.normal(size=(200, 2))
    y = (X[:, 0] + 0.8 * g.normal(size=200) > 0).astype(int)  # noisy labels
    acc, scored = iv_oob.oob_accuracy(X, y, nn1_fit, nn1_predict, 50, rng(1))
    assert scored == 1.0
    # brute force: replay the same bags and count votes row by row
    g2 = rng(1)
    votes = np.zeros((200, 2))
    for _ in range(50):
        idx = g2.integers(0, 200, size=200)
        for i in set(range(200)) - set(idx.tolist()):
            votes[i, nn1_predict((X[idx], y[idx]), X[i : i + 1])[0]] += 1
    assert acc == pytest.approx((votes.argmax(1) == y).mean())
    # wrong: letting every model vote on every row; 1-NN then remembers each label
    g3 = rng(1)
    allv = np.zeros((200, 2))
    for _ in range(50):
        idx = g3.integers(0, 200, size=200)
        allv[np.arange(200), nn1_predict((X[idx], y[idx]), X)] += 1
    assert (allv.argmax(1) == y).mean() == 1.0 and acc == pytest.approx(0.73)
    # few models: some rows are never out of bag (each with probability (1 - 0.368)^m)
    _, scored3 = iv_oob.oob_accuracy(X, y, nn1_fit, nn1_predict, 3, rng(2))
    assert scored3 < 1.0
    assert (1 - math.exp(-1)) ** 3 == pytest.approx(0.2526, abs=1e-4)


def test_q20():
    from sklearn.naive_bayes import MultinomialNB

    g = rng(20)
    X = g.poisson(0.5, size=(80, 30))
    y = g.integers(0, 3, size=80)
    _, log_prior, log_lik = iv_nb_counts.nb_fit(X, y)
    m = MultinomialNB().fit(X, y)
    Xq = g.poisson(0.5, size=(20, 30))
    assert np.allclose(iv_nb_predict.nb_log_proba(Xq, log_prior, log_lik), m.predict_log_proba(Xq))
    # a long document: 3,000 words
    long = g.multinomial(3000, np.full(30, 1 / 30))[None, :]
    got = iv_nb_predict.nb_log_proba(long, log_prior, log_lik)
    assert np.isfinite(got).all() and np.allclose(np.exp(got).sum(), 1.0)
    assert np.allclose(got, m.predict_log_proba(long))
    # wrong: multiplying probabilities underflows to 0 / 0
    joint = np.exp(long @ log_lik.T + log_prior)
    assert (joint == 0).all()
    with np.errstate(invalid="ignore"):
        assert np.isnan(joint / joint.sum()).all()


def test_q21():
    from sklearn.naive_bayes import GaussianNB

    g = rng(21)
    X = g.normal(size=(90, 4))
    y = g.integers(0, 3, size=90)
    X[y == 1, 2] = 5.0  # a feature constant inside class 1
    _, mu, var, log_prior = iv_gauss_nb.gnb_fit(X, y)
    m = GaussianNB().fit(X, y)
    Xq = g.normal(size=(30, 4))
    got = iv_gauss_nb.gnb_log_proba(Xq, mu, var, log_prior)
    assert np.isfinite(got).all()
    assert np.allclose(got, m.predict_log_proba(Xq))
    # wrong: no smoothing divides by a zero variance
    raw = np.stack([X[y == c].var(0) for c in range(3)])
    assert raw[1, 2] == 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        bad = ((Xq[:, None, :] - mu) ** 2 / raw).sum(2)
    assert np.isinf(bad[:, 1]).all()


def test_q22():
    from sklearn.naive_bayes import BernoulliNB, MultinomialNB

    g = rng(22)
    X = (g.random((100, 15)) < 0.3).astype(int)
    y = g.integers(0, 2, size=100)
    X[y == 1, 0] = 1  # word 0 is in every class-1 document
    _, log_prior, log_p, log_q = iv_bernoulli_nb.bnb_fit(X, y)
    m = BernoulliNB(alpha=1.0).fit(X, y)
    Xq = (g.random((40, 15)) < 0.3).astype(int)
    joint = iv_bernoulli_nb.bnb_log_joint(Xq, log_prior, log_p, log_q)
    assert np.allclose(joint, m._joint_log_likelihood(Xq))
    assert (joint.argmax(1) == m.predict(Xq)).all()
    # wrong: ignoring absent words (multinomial on 0/1) misses the evidence of a missing word 0
    mm = MultinomialNB(alpha=1.0).fit(X, y)
    q = np.zeros((1, 15), dtype=int)
    q[0, 5] = 1
    assert m.predict(q)[0] == 0 and mm.predict(q)[0] == 1
    assert m.predict_proba(q)[0, 0] == pytest.approx(0.973, abs=5e-4)
    assert mm.predict_proba(q)[0, 1] == pytest.approx(0.602, abs=5e-4)
    assert iv_bernoulli_nb.bnb_log_joint(q, log_prior, log_p, log_q).argmax() == 0
    assert (mm.predict(Xq) != m.predict(Xq)).sum() == 19


def test_q23():
    from sklearn.decomposition import PCA

    g = rng(23)
    X = g.normal(size=(200, 6)) @ g.normal(size=(6, 6)) + 10.0
    mean, comp, var, ratio = iv_pca_svd.pca(X, 3)
    p = PCA(3, svd_solver="full").fit(X)
    assert np.allclose(var, p.explained_variance_) and np.allclose(ratio, p.explained_variance_ratio_)
    assert np.allclose(np.abs(comp), np.abs(p.components_))
    assert np.allclose(np.abs(iv_pca_svd.pca_transform(X, mean, comp)), np.abs(p.transform(X)))
    # the sign rule makes the answer the same on every run and machine
    assert (comp[np.arange(3), np.abs(comp).argmax(1)] > 0).all()
    # variance along a component equals its eigenvalue of the covariance
    assert np.allclose(np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1][:3], var)
    # wrong: without centring the first direction points at the mean
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    cos = abs(Vt[0] @ mean) / np.linalg.norm(mean)
    assert cos > 0.99


def test_q24():
    from sklearn.metrics import roc_auc_score

    s = np.array([0.9, 0.8, 0.8, 0.4, 0.3])
    y = np.array([1, 0, 1, 1, 0])
    assert iv_auc_rank.auc(s, y) == pytest.approx(0.75)
    g = rng(24)
    for _ in range(50):
        n = int(g.integers(2, 60))
        s = g.integers(0, 6, size=n).astype(float)  # many ties
        y = g.integers(0, 2, size=n)
        if y.min() == y.max():
            continue
        pairs = [(a > b) + 0.5 * (a == b) for a in s[y == 1] for b in s[y == 0]]
        assert iv_auc_rank.auc(s, y) == pytest.approx(np.mean(pairs))
        assert iv_auc_rank.auc(s, y) == pytest.approx(roc_auc_score(y, s))
    # wrong: ordinal ranks ignore ties
    s = np.array([0.9, 0.8, 0.8, 0.4, 0.3])
    y = np.array([1, 0, 1, 1, 0]).astype(bool)
    r = np.empty(5)
    r[np.argsort(s, kind="stable")] = np.arange(1, 6)
    wrong = (r[y].sum() - 6) / 6
    assert wrong == pytest.approx(5 / 6)
    with pytest.raises(ValueError):
        iv_auc_rank.auc([0.1, 0.2], [1, 1])


def test_q25():
    g = rng(25)
    y = np.zeros(1000, dtype=int)
    y[g.choice(1000, 10, replace=False)] = 1
    fold = iv_stratified.stratified_folds(y, 5, g)
    assert np.bincount(fold[y == 1], minlength=5).tolist() == [2] * 5
    for _ in range(100):
        n = int(g.integers(10, 200))
        y = g.integers(0, 4, size=n)
        k = int(g.integers(2, 7))
        fold = iv_stratified.stratified_folds(y, k, g)
        sizes = np.bincount(fold, minlength=k)
        assert sizes.max() - sizes.min() <= 1
        for c in np.unique(y):
            per = np.bincount(fold[y == c], minlength=k)
            assert per.max() - per.min() <= 1

    # wrong: each class restarts at fold 0, so fold 0 collects the remainders
    def wrong(y, k, g):
        fold = np.empty(len(y), dtype=int)
        for c in np.unique(y):
            idx = g.permutation(np.flatnonzero(y == c))
            fold[idx] = np.arange(len(idx)) % k
        return fold

    y = np.repeat(np.arange(4), 6)  # four classes of 6 rows, 5 folds
    sizes = np.bincount(wrong(y, 5, g), minlength=5)
    assert sizes.tolist() == [8, 4, 4, 4, 4]
    assert np.bincount(iv_stratified.stratified_folds(y, 5, g), minlength=5).max() == 5


RAW = pd.DataFrame(
    {
        "customer": [" C1 ", "c1", "C2", "C2", "C3"],
        "plan": ["Basic", "basic", "PRO ", "pro", " "],
        "fee": ["12.5", "12.5", "abc", "30", "20"],
        "updated": ["2026-03-01", "2026-03-01", "2026-03-02", "2026-03-05", "2026-02-28"],
    }
)


def test_q26():
    df, unreadable = iv_clean_table.clean_customers(RAW)
    assert unreadable == 1
    assert df["customer"].tolist() == ["C1", "C2", "C3"]
    assert df["plan"].tolist()[:2] == ["basic", "pro"] and pd.isna(df["plan"][2])
    assert df["fee"].tolist() == [12.5, 30.0, 20.0]
    assert df["updated"].dt.day.tolist() == [1, 5, 28]
    # wrong: dropping duplicates before normalising keeps " C1 " and "c1" apart
    wrong = RAW.drop_duplicates("customer")
    assert len(wrong) == 4
    # and a numeric cast without coerce stops on "abc"
    with pytest.raises(ValueError):
        RAW["fee"].astype(float)


# ------------------------------------------------------------------------------------------- three stars
def test_q27():
    g = rng(27)
    X, _ = blobs(200, [[0, 0], [5, 0], [0, 5]], scale=0.6, seed=27)
    C0 = X[[0, 200, 400]].copy()
    C, seen = iv_minibatch_km.minibatch_kmeans(X, C0, 30, 200, g)
    full = iv_lloyd.lloyd(X, C0)[1]
    assert np.abs(C - full).max() < 0.1
    assert seen.sum() == 30 * 200
    # each centre is exactly the mean of every sampled point it won
    g1, g2 = rng(5), rng(5)
    C, _ = iv_minibatch_km.minibatch_kmeans(X, C0, 10, 7, g1)
    Cb = C0.copy()
    won = [[] for _ in range(3)]
    for _ in range(7):
        B = X[g2.integers(0, len(X), size=10)]
        lab, _ = iv_assign.assign(B, Cb)
        for x, j in zip(B, lab, strict=True):
            won[j].append(x)
        for j in range(3):
            if won[j]:
                Cb[j] = np.mean(won[j], axis=0)
    assert np.allclose(C, Cb)

    # wrong: a fixed step of 0.5 keeps jumping to the latest batch
    def wrong(X, C, batch, steps, g):
        C = C.copy()
        for _ in range(steps):
            B = X[g.integers(0, len(X), size=batch)]
            lab, _ = iv_assign.assign(B, C)
            for j in np.unique(lab):
                C[j] += 0.5 * (B[lab == j].mean(0) - C[j])
        return C

    jitter = [np.abs(wrong(X, C0, 30, 200, rng(s)) - full).max() for s in range(5)]
    assert max(jitter) > np.abs(iv_minibatch_km.minibatch_kmeans(X, C0, 30, 200, rng(0))[0] - full).max()


def test_q28():
    from sklearn.metrics import silhouette_samples

    X, lab = blobs(40, [[0, 0], [3, 0], [0, 3]], scale=1.0, seed=28)
    lab = lab.copy()
    lab[0] = 2
    X = np.vstack([X, [[10.0, 10.0]]])
    lab = np.append(lab, 3)  # a cluster of one point
    for chunk in (7, 1024):
        s = iv_silhouette.silhouette(X, lab, chunk=chunk)
        assert np.allclose(s, silhouette_samples(X, lab), atol=1e-9)
    assert s[-1] == 0.0
    # wrong: dividing the own-cluster sum by n_c, not n_c - 1, counts the zero self-distance
    mut = patched("iv_silhouette", "np.maximum(size[own] - 1, 1)", "np.maximum(size[own], 1)")
    assert not np.allclose(mut.silhouette(X, lab), silhouette_samples(X, lab), atol=1e-3)
    # memory: a full n x n matrix for 10^6 points is 8 TB; a chunk of 1,024 rows is 8.2 GB
    assert 1024 * 10**6 * 8 / 1e9 == pytest.approx(8.192)
    assert 10**6 * 10**6 * 8 / 1e12 == 8.0


def test_q29():
    from sklearn.linear_model import Lasso

    g = rng(29)
    X = g.normal(size=(100, 8))
    y = X @ np.array([3.0, -2.0, 0, 0, 1.5, 0, 0, 0]) + 0.5 * g.normal(size=100)
    for alpha in (0.01, 0.1, 0.5):
        w, sweeps = iv_lasso_cd.lasso_cd(X, y, alpha)
        m = Lasso(alpha=alpha, fit_intercept=False, tol=1e-14, max_iter=100_000).fit(X, y)
        assert np.allclose(w, m.coef_, atol=1e-8)
        # optimality: |X_j^T r / n| <= alpha, with equality and the sign of w_j where w_j != 0
        c = X.T @ (y - X @ w) / len(y)
        assert (np.abs(c) <= alpha + 1e-9).all()
        nz = w != 0
        assert np.allclose(c[nz], alpha * np.sign(w[nz]), atol=1e-8)
    # alpha above max |X^T y| / n zeroes everything
    top = np.abs(X.T @ y).max() / len(y)
    assert (iv_lasso_cd.lasso_cd(X, y, top * 1.001)[0] == 0).all()
    assert (iv_lasso_cd.lasso_cd(X, y, top * 0.999)[0] != 0).sum() == 1
    # wrong: a threshold of n * alpha (the unscaled loss) zeroes far too much
    n = len(y)
    w_right = iv_lasso_cd.lasso_cd(X, y, 0.1)[0]
    w_wrong = iv_lasso_cd.lasso_cd(X, y, 0.1 * n)[0]
    assert (w_right != 0).tolist() == [True, True, False, False, True, False, False, False]
    assert (iv_lasso_cd.lasso_cd(X, y, 0.01)[0] != 0).all() and (w_wrong == 0).all()


def test_q30():
    from sklearn.linear_model import LogisticRegression

    X, y = logistic_data(n=400, d=4, seed=30)
    lam = 0.01
    b, w, it = iv_newton_logreg.fit_logreg_newton(X, y, lam)
    assert it == 7
    m = LogisticRegression(C=1 / (lam * len(y)), tol=1e-14, max_iter=10_000).fit(X, y)
    assert np.allclose(w, m.coef_[0], atol=1e-7) and b == pytest.approx(m.intercept_[0], abs=1e-7)
    # separable data: without the penalty the weights grow without bound
    Xs = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    ys = np.array([0.0, 0.0, 1.0, 1.0])
    b_pen, w_pen, it_pen = iv_newton_logreg.fit_logreg_newton(Xs, ys, 0.1)
    assert it_pen == 6 and w_pen[0] == pytest.approx(1.458, abs=5e-4) and abs(b_pen) < 1e-12
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        norms = []
        for iters in (5, 10, 20):
            try:
                _, w0, _ = iv_newton_logreg.fit_logreg_newton(Xs, ys, 0.0, iters=iters)
                norms.append(abs(w0[0]))
            except np.linalg.LinAlgError:
                norms.append(np.inf)
    assert norms[0] < norms[1] <= norms[2] and norms[1] > 5
    # the weight grows by about 1 per step: 4.8, 9.8, 19.8 after 5, 10, 20 steps
    assert [round(x, 1) for x in norms] == [4.8, 9.8, 19.8]

    # wrong: a Hessian without the p(1 - p) weights (here the bound X^T X / 4) converges only linearly
    def wrong(X, y, lam, iters=50, tol=1e-10):
        A = np.column_stack([np.ones(len(X)), X])
        P = lam * np.eye(A.shape[1])
        P[0, 0] = 0
        beta = np.zeros(A.shape[1])
        H = A.T @ A / (4 * len(y)) + P
        for it in range(1, iters + 1):
            g = A.T @ (iv_sigmoid.sigmoid(A @ beta) - y) / len(y) + P @ beta
            step = np.linalg.solve(H, g)
            beta -= step
            if np.abs(step).max() < tol:
                return it
        return iters

    assert wrong(X, y, lam) > 10


def test_q31():
    from sklearn.tree import DecisionTreeRegressor

    g = rng(31)
    X = f32(g.normal(size=(300, 3)))
    y = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] + 0.1 * g.normal(size=300)
    Xq = f32(g.normal(size=(200, 3)))
    for depth, leaf in ((1, 1), (3, 1), (4, 10), (6, 25)):
        tree = iv_reg_tree.fit_reg_tree(X, y, depth, leaf)
        m = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(X, y)
        got = iv_tree_predict.tree_predict(Xq, *tree)
        assert np.allclose(got, m.predict(Xq.astype(np.float32)), atol=1e-12)
        assert tree[2].tolist().count(-1) == m.get_n_leaves()
    # the split search against brute force on small cases with ties
    for _ in range(100):
        n = int(g.integers(2, 25))
        Xs = g.integers(0, 5, size=(n, 2)).astype(float)
        ys = g.normal(size=n)
        leaf = int(g.integers(1, 4))
        got = iv_sse_split.best_sse_split(Xs, ys, leaf)
        best = (((ys - ys.mean()) ** 2).sum(), None)
        for f in range(2):
            u = np.unique(Xs[:, f])
            for a, b in zip(u[:-1], u[1:], strict=True):
                L, R = ys[Xs[:, f] <= (a + b) / 2], ys[Xs[:, f] > (a + b) / 2]
                if min(len(L), len(R)) >= leaf:
                    sse = ((L - L.mean()) ** 2).sum() + ((R - R.mean()) ** 2).sum()
                    if sse < best[0] - 1e-9:
                        best = (sse, (f, (a + b) / 2))
        if best[1] is None:
            assert got is None
        else:  # ties in the error may round apart: compare the errors themselves
            f, t = got
            L, R = ys[Xs[:, f] <= t], ys[Xs[:, f] > t]
            assert min(len(L), len(R)) >= leaf
            sse = ((L - L.mean()) ** 2).sum() + ((R - R.mean()) ** 2).sum()
            assert sse == pytest.approx(best[0], abs=1e-9)
    # wrong: ignoring min_leaf grows leaves of one row
    tree = iv_reg_tree.fit_reg_tree(X, y, 8, 1)
    leaves = iv_tree_predict.tree_predict(X, tree[0], tree[1], tree[2], tree[3], np.arange(len(tree[4])))
    assert np.bincount(leaves)[np.bincount(leaves) > 0].min() == 1
    tree25 = iv_reg_tree.fit_reg_tree(X, y, 8, 25)
    leaves = iv_tree_predict.tree_predict(X, tree25[0], tree25[1], tree25[2], tree25[3], np.arange(len(tree25[4])))
    assert np.bincount(leaves)[np.bincount(leaves) > 0].min() >= 25


def test_q32():
    from sklearn.ensemble import GradientBoostingRegressor

    g = rng(32)
    X = f32(g.normal(size=(250, 3)))
    y = X[:, 0] ** 2 + np.sin(3 * X[:, 1]) + 0.1 * g.normal(size=250)
    Xq = f32(g.normal(size=(100, 3)))
    f0, stumps = iv_boost_stumps.boost(X, y, 60, 0.1)
    m = GradientBoostingRegressor(n_estimators=60, learning_rate=0.1, max_depth=1, random_state=0).fit(X, y)
    got = iv_boost_stumps.boost_predict(Xq, f0, stumps, 0.1)
    assert np.allclose(got, m.predict(Xq.astype(np.float32)), atol=1e-9)
    train_mse = [((y - iv_boost_stumps.boost_predict(X, f0, stumps[:r], 0.1)) ** 2).mean() for r in range(61)]
    assert all(a >= b - 1e-12 for a, b in zip(train_mse, train_mse[1:], strict=False))

    # wrong: every stump fits y instead of the residual; it learns one stump over and over
    def wrong(X, y, rounds, lr):
        F = np.full(len(y), y.mean())
        for _ in range(rounds):
            f, t = iv_sse_split.best_sse_split(X, y)
            go = X[:, f] <= t
            F += lr * np.where(go, y[go].mean(), y[~go].mean())
        return F

    wrong_mse = [((y - wrong(X, y, r, 0.1)) ** 2).mean() for r in (10, 60, 200)]
    assert wrong_mse[0] < wrong_mse[1] < wrong_mse[2] and wrong_mse[1] > 100 * train_mse[-1]  # it diverges
    assert round(wrong_mse[1], 1) == 58.6 and round(train_mse[-1], 2) == 0.44 and round(wrong_mse[2]) == 723


def test_q33():
    g = rng(33)
    X = g.normal(size=(200, 2))
    y = np.where(X[:, 0] ** 2 + X[:, 1] ** 2 > 1.2, 1, -1)
    # the stump search against brute force
    for _ in range(30):
        n = int(g.integers(2, 20))
        Xs = g.integers(0, 4, size=(n, 2)).astype(float)
        ys = g.choice([-1, 1], size=n)
        w = g.random(n)
        w /= w.sum()
        err = iv_adaboost.weighted_stump(Xs, ys, w)[0]
        best = min(w.sum() - abs(w @ (ys * np.where(Xs[:, f] > t, 1, -1))) for f in range(2)
                   for t in [-np.inf, *np.unique(Xs[:, f])])
        best = min(best, *(w @ (ys != s * np.where(Xs[:, f] > t, 1, -1)) for f in range(2)
                           for t in [-np.inf, *np.unique(Xs[:, f])] for s in (1, -1)))
        assert err == pytest.approx(best)
    model = iv_adaboost.adaboost(X, y, 40)
    # each new weighting makes the stump just used a coin toss: weighted error exactly 1/2
    w = np.full(len(y), 1 / len(y))
    bound = 1.0
    for a, f, t, s in model:
        h = np.where(X[:, f] > t, s, -s)
        e = w @ (h != y)
        bound *= 2 * math.sqrt(e * (1 - e))
        w = w * np.exp(-a * y * h)
        w /= w.sum()
        assert w @ (h != y) == pytest.approx(0.5)
    train_err = (iv_adaboost.adaboost_predict(X, model) != y).mean()
    assert train_err <= bound and train_err < 0.2
    # wrong: a vote of log((1 - e) / e), twice too large, overshoots the 1/2
    w = np.full(len(y), 1 / len(y))
    e, f, t, s = iv_adaboost.weighted_stump(X, y, w)
    h = np.where(X[:, f] > t, s, -s)
    w2 = w * np.exp(-np.log((1 - e) / e) * y * h)
    w2 /= w2.sum()
    assert w2 @ (h != y) > 0.55
    # a separable set: one stump, then stop
    Xp = np.array([[0.0], [1.0], [2.0], [3.0]])
    assert len(iv_adaboost.adaboost(Xp, np.array([-1, -1, 1, 1]), 10)) == 1


def test_q34():
    docs = [("cheap pills now".split(), "spam"), ("meeting moved to noon".split(), "ham"),
            ("cheap cheap offer".split(), "spam"), ("lunch at noon".split(), "ham"),
            ("project meeting notes and lunch plans for the team".split(), "ham")]
    nb = iv_nb_online.OnlineNB()
    for words, c in docs:
        nb.partial_fit(words, c)
    # the same numbers as a batch fit on the final vocabulary
    vocab = sorted(nb.vocab)
    X = np.array([[w.count(v) for v in vocab] for w, _ in docs])
    y = np.array([c for _, c in docs])
    classes, log_prior, log_lik = iv_nb_counts.nb_fit(X, y)
    q = "cheap lunch".split()
    xq = np.array([[q.count(v) for v in vocab]])
    batch = dict(zip(classes, (xq @ log_lik.T + log_prior)[0], strict=True))
    online = nb.log_joint(q)
    assert all(online[c] == pytest.approx(batch[c]) for c in classes)
    # a word no class has seen changes nothing
    assert nb.log_joint(q + ["zebra"]) == online
    # wrong: scoring "zebra" with count 0 favours the class with fewer tokens (spam 6, ham 16)
    assert (nb.tokens["spam"], nb.tokens["ham"], len(nb.vocab)) == (6, 16, 17)
    V = len(nb.vocab)
    extra = {c: math.log(nb.alpha) - math.log(nb.tokens[c] + nb.alpha * V) for c in nb.docs}
    assert extra["spam"] - extra["ham"] == pytest.approx(math.log(33 / 23))
    base = nb.log_joint("offer noon".split())
    assert base["ham"] - base["spam"] == pytest.approx(0.089, abs=5e-4)
    wrong = {c: base[c] + extra[c] for c in base}
    assert max(base, key=base.get) == "ham" and max(wrong, key=wrong.get) == "spam"
    # learning a new word changes every class's denominator, so nothing can be cached per class
    before = nb.log_joint(["noon"])["spam"]
    nb.partial_fit(["brand", "new"], "ham")
    assert nb.log_joint(["noon"])["spam"] < before


def test_q35():
    g = rng(35)
    n, d = 400, 60
    scales = np.array([5.0, 3.0, 2.0] + [0.5] * (d - 3))
    Q, _ = np.linalg.qr(g.normal(size=(d, d)))
    X = (g.normal(size=(n, d)) * scales) @ Q.T + 2.0
    V, var, it = iv_power_pca.top_components(X, 3)
    _, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    assert np.allclose(np.abs(V.T @ Vt[:3].T), np.eye(3), atol=1e-8)
    assert np.allclose(var, s[:3] ** 2 / (n - 1), rtol=1e-10)
    assert it == 23
    # a smaller gap converges more slowly: the rate is lambda_4 / lambda_3 per pass
    scales2 = scales.copy()
    scales2[3] = 1.9
    X2 = (g.normal(size=(n, d)) * scales2) @ Q.T
    assert iv_power_pca.top_components(X2, 3)[2] == 124

    # wrong: normalising each column alone lets all of them collapse onto the top direction
    def wrong(X, k, iters=300):
        Xc = X - X.mean(0)
        V = rng(0).normal(size=(X.shape[1], k))
        for _ in range(iters):
            V = Xc.T @ (Xc @ V)
            V /= np.linalg.norm(V, axis=0)
        return V

    Vw = wrong(X, 3)
    assert (np.abs(Vw.T @ Vt[0]) > 0.999).all()


def test_q36():
    from sklearn.model_selection import GroupKFold

    g = rng(36)
    for _ in range(50):
        n_groups = int(g.integers(5, 40))
        sizes = g.integers(1, 30, size=n_groups)
        groups = np.repeat(np.arange(n_groups), sizes)
        g.shuffle(groups)
        k = int(g.integers(2, 6))
        fold = iv_group_kfold.group_folds(groups, k)
        for gr in np.unique(groups):
            assert len(np.unique(fold[groups == gr])) == 1
        load = np.bincount(fold, minlength=k)
        assert load.max() - load.min() <= sizes.max()
        sk = np.empty(len(groups), dtype=int)
        for f, (_, te) in enumerate(GroupKFold(k).split(groups, groups=groups)):
            sk[te] = f
        assert sorted(np.bincount(sk, minlength=k)) == sorted(load)
    with pytest.raises(ValueError):
        iv_group_kfold.group_folds(np.array([1, 1, 2]), 3)
    # wrong: a stratified-style deal of rows puts one patient in several folds
    groups = np.repeat(np.arange(10), 10)
    rows = np.arange(100) % 5
    assert any(len(np.unique(rows[groups == gr])) > 1 for gr in range(10))


# ------------------------------------------------------------------------------------------- four stars
def test_q37():
    from sklearn.cluster import KMeans

    X, _ = blobs(80, [[0, 0], [4, 0], [0, 4], [4, 4], [2, 8]], scale=0.8, seed=37)
    labels, C, inertia = iv_kmeans_full.kmeans(X, 5, seed=0)
    sk = KMeans(5, n_init=10, random_state=0).fit(X)
    assert inertia == pytest.approx(sk.inertia_, rel=1e-6)
    assert (np.bincount(labels, minlength=5) > 0).all()
    assert inertia == pytest.approx(((X - C[labels]) ** 2).sum())
    # more restarts never hurt
    one = iv_kmeans_full.kmeans(X, 5, n_init=1, seed=3)[2]
    assert iv_kmeans_full.kmeans(X, 5, n_init=20, seed=3)[2] <= one + 1e-9
    # duplicates and k at the number of distinct points
    D = np.repeat(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), 4, axis=0)
    lab, C, inertia = iv_kmeans_full.kmeans(D, 3)
    assert inertia == pytest.approx(0.0) and len(np.unique(lab)) == 3
    with pytest.raises(ValueError):
        iv_kmeans_full.kmeans(D[:2], 3)
    # wrong: tol not scaled by the data's variance; in thousandths of the units it stops far too early
    mut = patched("iv_kmeans_full", "tol = tol * X.var(0).mean()", "tol = tol")
    right = [iv_kmeans_full.kmeans(X * 1e-3, 5, n_init=1, seed=s)[2] for s in range(6)]
    wrong = [mut.kmeans(X * 1e-3, 5, n_init=1, seed=s)[2] for s in range(6)]
    assert all(w >= r - 1e-15 for w, r in zip(wrong, right, strict=True)) and max(
        w / r for w, r in zip(wrong, right, strict=True)) > 2
    assert mut.kmeans(X * 1e3, 5, n_init=1, seed=1)[2] == pytest.approx(right[1] * 1e12)  # strict in millimetres


def test_q38():
    from sklearn.datasets import load_digits

    digits = load_digits()
    X, y = digits.data / 16.0, digits.target
    perm = rng(38).permutation(len(y))
    tr, va, te = perm[:1000], perm[1000:1400], perm[1400:]
    W, b, epoch = iv_softmax_reg.train_softmax(X[tr], y[tr], X[va], y[va], 10)
    acc = ((X[te] @ W + b).argmax(1) == y[te]).mean()
    assert acc > 0.93 and 1 <= epoch < 200
    # the gradient against central differences, in float64
    g = rng(1)
    W0, b0 = 0.1 * g.normal(size=(64, 10)), 0.1 * g.normal(size=10)
    _, gW, gb = iv_softmax_reg.loss_grad(W0, b0, X[:50], y[:50], 1e-2)
    h = 1e-6
    for i, j in [(3, 2), (20, 7), (40, 0)]:
        E = np.zeros_like(W0)
        E[i, j] = h
        num = (iv_softmax_reg.loss_grad(W0 + E, b0, X[:50], y[:50], 1e-2)[0]
               - iv_softmax_reg.loss_grad(W0 - E, b0, X[:50], y[:50], 1e-2)[0]) / (2 * h)
        assert num == pytest.approx(gW[i, j], rel=1e-5, abs=1e-9)
    e = np.zeros(10)
    e[4] = h
    num = (iv_softmax_reg.loss_grad(W0, b0 + e, X[:50], y[:50], 1e-2)[0]
           - iv_softmax_reg.loss_grad(W0, b0 - e, X[:50], y[:50], 1e-2)[0]) / (2 * h)
    assert num == pytest.approx(gb[4], rel=1e-5)
    # a uniform model starts at ln 10
    assert iv_softmax_reg.loss_grad(np.zeros((64, 10)), np.zeros(10), X, y, 0.0)[0] == pytest.approx(math.log(10))
    # wrong: without the max shift, logits of 1000 overflow
    Z = np.array([[1000.0, 0.0]])
    with np.errstate(over="ignore", invalid="ignore"):
        naive = Z - np.log(np.exp(Z).sum(1, keepdims=True))
    assert not np.isfinite(naive).all()
    assert np.allclose(iv_softmax_reg.log_softmax(Z), [[0.0, -1000.0]])


def test_q39():
    from sklearn.tree import DecisionTreeClassifier

    g = rng(39)
    X = f32(g.normal(size=(400, 4)))
    y = ((X[:, 0] > 0.3).astype(int) + (X[:, 1] + X[:, 2] > 0).astype(int))  # three classes
    flip = g.random(400) < 0.1
    y[flip] = g.integers(0, 3, size=flip.sum())
    Xq = f32(g.normal(size=(300, 4)))
    agree = {}
    for depth, leaf in ((1, 1), (2, 1), (3, 5), (6, 10), (10, 1)):
        tree = iv_tree_clf.fit_tree_clf(X, y, 3, depth, leaf)
        m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(X, y)
        got = iv_tree_predict.tree_predict(Xq, *tree).argmax(1)
        agree[depth] = (got == m.predict(Xq.astype(np.float32))).mean()
        # the training impurity of the leaves, weighted, is the same: both trees are greedy-optimal
        lw = iv_tree_predict.tree_predict(X, *tree)
        ours = np.mean(1 - (lw**2).sum(1))
        theirs = np.mean(1 - (m.predict_proba(X.astype(np.float32)) ** 2).sum(1))
        if depth <= 3:
            assert ours == pytest.approx(theirs, abs=1e-12)
            assert np.allclose(tree[1][tree[2] != -1], m.tree_.threshold[m.tree_.children_left != -1])
    assert agree[1] == agree[2] == agree[3] == 1.0 and min(agree.values()) > 0.9
    # a deep tree fits the training set: every leaf pure
    tree = iv_tree_clf.fit_tree_clf(X, y, 3, 50, 1)
    assert (iv_tree_predict.tree_predict(X, *tree).argmax(1) == y).all()
    # depth 0 predicts the class shares of the root
    root = iv_tree_clf.fit_tree_clf(X, y, 3, 0, 1)
    assert np.allclose(root[4][0], np.bincount(y) / len(y))
    # deep down, ties broken differently change even the training impurity (library seeds 0-1 against 2-3)
    imp = [np.mean(1 - (DecisionTreeClassifier(max_depth=10, random_state=r).fit(X, y).predict_proba(X) ** 2)
                   .sum(1)) for r in range(4)]
    deep = iv_tree_clf.fit_tree_clf(X, y, 3, 10, 1)
    ours = np.mean(1 - (iv_tree_predict.tree_predict(X, *deep) ** 2).sum(1))
    assert [round(v, 4) for v in imp] == [0.0133, 0.0133, 0.017, 0.017] and round(ours, 4) == 0.0133
    # wrong: no purity test; best_split returns zero-gain splits and pure nodes are split to the depth limit
    mut = patched("iv_tree_clf", "if depth == max_depth or val[j].max() == 1.0:", "if depth == max_depth:")
    assert (len(deep[0]), len(mut.fit_tree_clf(X, y, 3, 10, 1)[0])) == (161, 321)


def churn_csv(n=500, seed=40):
    g = rng(seed)
    region = g.choice([" North", "north", "SOUTH", "south ", "East", ""], size=n)
    tenure = g.integers(1, 60, size=n).astype(object)
    spend = np.round(g.gamma(2.0, 30.0, size=n), 2).astype(object)
    z = -1.0 + 0.04 * np.asarray(tenure, float) * -1 + 0.02 * np.asarray(spend, float)
    z += np.where(np.char.strip(np.char.lower(region.astype(str))) == "south", 0.8, 0.0)
    churned = (g.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    tenure[g.random(n) < 0.05] = "?"
    spend[g.random(n) < 0.05] = "unknown"
    df = pd.DataFrame({"id": np.arange(n), "region": region, "tenure": tenure, "spend": spend,
                       "churned": churned})
    return df.to_csv(index=False)


def test_q40():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df = iv_pipeline_round.read_clean(io.StringIO(churn_csv()))
    assert set(df["region"].dropna()) == {"north", "south", "east"}
    assert df["tenure"].isna().sum() > 0 and df["spend"].isna().sum() > 0
    mean_auc, scores = iv_pipeline_round.cv_auc(df, k=5, lam=1e-2, seed=0)
    assert 0.5 < mean_auc < 1.0 and len(scores) == 5
    assert round(mean_auc, 3) == 0.729 and round(min(scores), 2) == 0.64 and round(max(scores), 2) == 0.81
    # the same folds through scikit-learn's pipeline
    y = df["churned"].to_numpy(float)
    fold = iv_stratified.stratified_folds(y, 5, rng(0))
    sk = []
    for f in range(5):
        tr, te = df[fold != f].copy(), df[fold == f].copy()
        levels = sorted(tr["region"].dropna().unique())
        for d in (tr, te):
            d["region"] = d["region"].fillna("(missing)")
        pre = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["tenure", "spend"]),
            ("cat", OneHotEncoder(categories=[levels], handle_unknown="ignore"), ["region"]),
        ])
        lr = LogisticRegression(C=1 / (1e-2 * len(tr)), tol=1e-12, max_iter=10_000)
        model = make_pipeline(pre, lr).fit(tr, y[fold != f])
        sk.append(roc_auc_score(y[fold == f], model.decision_function(te)))
    assert np.allclose(scores, sk, atol=1e-6)
    # wrong: medians, means and scales taken from all rows leak the test fold into training
    leaky = []
    for f in range(5):
        A, B = iv_pipeline_round.design(df, df)
        tr = fold != f
        b, w, _ = iv_newton_logreg.fit_logreg_newton(A[tr], y[tr], 1e-2)
        leaky.append(iv_auc_rank.auc(B[~tr] @ w + b, y[~tr]))
    assert not np.allclose(leaky, scores, atol=1e-9)


@pytest.mark.reference
def test_q15_reference():
    """The step count the answer quotes depends on the order of floating-point sums."""
    X, y = logistic_data(seed=15)
    assert iv_logreg_gd.fit_logreg_gd(X, y, 0.1)[2] == 194


@pytest.mark.reference
def test_q38_reference():
    from sklearn.datasets import load_digits

    digits = load_digits()
    X, y = digits.data / 16.0, digits.target
    perm = rng(38).permutation(len(y))
    tr, va, te = perm[:1000], perm[1000:1400], perm[1400:]
    W, b, epoch = iv_softmax_reg.train_softmax(X[tr], y[tr], X[va], y[va], 10)
    acc = ((X[te] @ W + b).argmax(1) == y[te]).mean()
    assert round(acc, 3) == 0.967 and epoch == 91 and len(te) == 397


def test_listing_widths():
    for path in (Path(__file__).resolve().parents[1] / "python").glob("iv_*.py"):
        lines = path.read_text().splitlines()
        assert len(lines) <= 40, path.name
        assert max(map(len, lines)) <= 88, path.name


def test_q_count():
    names = [n for n in globals() if n.startswith("test_q") and n[6:].isdigit()]
    assert sorted(int(n[6:]) for n in names) == list(range(1, 41))
    assert all(isinstance(k, int) for k in NONNUMERIC)
