"""Book 20, chapter 9 (Leakage and Evaluation): each leak planted in a seeded table, scored leaky and clean."""

import math
import warnings

import numpy as np
from scipy import stats
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

NONNUMERIC = {
    2: "the split rule (group by patient) is a design choice; question 17 measures the group leak",
    3: "which features are known on the prediction date is a reading of the timestamps",
    13: "what each split measures is a definition",
    14: "evaluation design for retrieval; nothing to compute",
}


def test_q1():
    r = np.random.default_rng(0)
    x = r.standard_normal((100, 10_000))
    y = r.permutation(np.r_[np.ones(50), np.zeros(50)]).astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    # (a) a scaler fitted on all rows barely moves a noise model
    xs = (x - x.mean(0)) / x.std(0)
    a = cross_val_score(LogisticRegression(max_iter=2000), xs[:, :20], y, cv=cv).mean()
    b = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=2000)), x, y, cv=cv).mean()
    assert abs(a - 0.5) < 0.15 and abs(b - 0.5) < 0.15
    # (d) target encoding on all rows of 50 small categories
    cat = r.integers(0, 50, 100)
    means = np.array([y[cat == c].mean() if (cat == c).any() else 0.5 for c in range(50)])
    enc = means[cat][:, None]
    leaky = cross_val_score(LogisticRegression(), enc, y, cv=cv).mean()
    assert leaky > 0.7


def run_selection(seed):
    r = np.random.default_rng(seed)
    x = r.standard_normal((100, 10_000))
    y = r.permutation(np.r_[np.ones(50), np.zeros(50)]).astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    xs = SelectKBest(f_classif, k=20).fit_transform(x, y)
    leaky = cross_val_score(LogisticRegression(max_iter=1000), xs, y, cv=cv).mean()
    clean = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), x, y, cv=cv).mean()
    return leaky, clean


def test_q7():
    res = np.array([run_selection(s) for s in range(10)])
    assert round(res[:, 0].mean(), 2) == 0.88 and round(res[:, 0].std(), 2) == 0.04
    assert round(res[:, 1].mean(), 2) == 0.48 and round(res[:, 1].std(), 2) == 0.06
    assert round(1 / math.sqrt(100), 1) == 0.1 and stats.norm.isf(10 / 10_000) > 3


def test_q4():
    assert math.isclose(0.08 * 0.99 + 0.92 * 0.80, 0.8152) and round(0.8152 - 0.80, 3) == 0.015


def test_q5():
    r = np.random.default_rng(1)
    n = 5000
    cid = np.arange(n)
    y = np.where(cid > 4000, r.random(n) < 0.5, r.random(n) < 0.05)
    assert roc_auc_score(y, cid) > 0.8


def test_q6():
    assert round(1 / math.sqrt(7), 2) == 0.38
    r = np.random.default_rng(2)
    s = r.standard_normal(400_000)
    feat = np.convolve(s, np.ones(7) / 7, mode="valid")
    today = s[6:]
    assert abs(np.corrcoef(feat, today)[0, 1] - 1 / math.sqrt(7)) < 0.005
    past = np.convolve(s, np.ones(7) / 7, mode="valid")[:-1]
    assert abs(np.corrcoef(past, s[7:])[0, 1]) < 0.01


def test_q8():
    for a, m in ((1, 0.96), (0.98, 0.9416)):
        assert math.isclose(a * 0.96 + (1 - a) * 0.04, m)
    assert math.isclose(0.04 + 0.92 * 0.5, 0.5)
    assert round(math.sqrt(0.957 * 0.043 / 1000), 4) > 0.004
    true = [(m - 0.04) / 0.92 for m in (0.955, 0.959)]
    assert [round(100 * a, 2) for a in true] == [99.46, 99.89] and round(100 * (true[1] - true[0]), 2) == 0.43


def test_q9():
    # a row dated 31 May covers to 30 June; one dated 1 June covers to 1 July: 29 shared days
    may31, june1 = 151, 152
    a, b = set(range(may31, may31 + 30)), set(range(june1, june1 + 30))
    assert len(a & b) == 29
    last_ok = june1 - 30 - 1
    assert last_ok + 30 < june1


def test_q10():
    assert round(1 - 0.2**4, 3) == 0.998 and round(1 - 0.2**5, 4) == 0.9997
    r = np.random.default_rng(3)
    hits = []
    for _ in range(200):
        test = r.permutation(5000) < 1000
        img = np.arange(5000) // 5
        in_train = np.bincount(img[~test], minlength=1000)
        hits.append((in_train[img[test]] > 0).mean())
    assert abs(np.mean(hits) - 0.998) < 0.001


def test_q11():
    losses = np.linspace(2.0, 1.6, 1001)
    assert math.isclose(losses.mean(), 1.8) and losses[-1] < 1.65


def test_q12():
    r = np.random.default_rng(4)
    n = 200_000
    amount = r.exponential(1.0, n)
    fraud = r.random(n) < 0.01
    amount[fraud] *= 3
    flagged = amount > 4
    label = fraud & flagged
    assert label.sum() < fraud.sum()
    assert roc_auc_score(label, amount > 4) > 0.95 and roc_auc_score(fraud, amount > 4) < 0.85
    assert 20 / 0.001 == 20_000


def test_q15():
    y = np.r_[np.ones(100), np.zeros(1000)]
    notes = np.r_[np.ones(100), np.ones(100), np.zeros(900)]
    assert math.isclose(roc_auc_score(y, notes), 0.95)


def test_q16():
    n, cut = 100, 80
    idx = np.arange(1, n + 1)
    cov = np.minimum.outer(idx, idx).astype(float)
    centre = np.eye(n) - np.ones((n, n)) / n
    cc = centre @ cov @ centre.T
    s11, s21, s22 = cc[:cut, :cut], cc[cut:, :cut], cc[cut:, cut:]
    cond = s22 - s21 @ np.linalg.pinv(s11) @ s21.T
    assert round(np.diag(cond).mean(), 2) == 2.09 and np.mean(np.arange(1, 21)) == 10.5
    r = np.random.default_rng(10)
    walks = np.cumsum(r.standard_normal((20_000, n)), 1)
    c = walks - walks.mean(1, keepdims=True)
    fit, test = slice(0, 15_000), slice(15_000, None)
    coef = np.linalg.lstsq(c[fit, :cut], c[fit, cut:], rcond=None)[0]
    leaky = np.mean((c[test, :cut] @ coef - c[test, cut:]) ** 2)
    assert abs(leaky - 2.09) < 0.1
    past = walks - walks[:, :cut].mean(1, keepdims=True)
    honest = np.mean((past[test, cut:] - past[test, cut - 1 : cut]) ** 2)
    assert abs(honest - 10.5) < 0.3


def group_sim(seed, split, clf):
    r = np.random.default_rng(seed)
    p, m = 200, 5
    pid = np.repeat(np.arange(p), m)
    lab = np.repeat(r.integers(0, 2, p), m)
    x = np.repeat(r.standard_normal((p, 20)) * 2, m, axis=0) + 0.5 * r.standard_normal((p * m, 20))
    x[:, 0] += 1.5 * lab
    if split == "scan":
        pred = cross_val_predict(clf, x, lab, cv=KFold(5, shuffle=True, random_state=1))
    else:
        pred = cross_val_predict(clf, x, lab, cv=GroupKFold(5), groups=pid)
    return (pred == lab).mean()


def test_q17():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        knn = [np.mean([group_sim(s, sp, KNeighborsClassifier(1)) for s in range(5)]) for sp in ("scan", "group")]
        lin = [np.mean([group_sim(s, sp, LogisticRegression(max_iter=2000)) for s in range(5)]) for sp in ("scan", "group")]
    assert knn[0] == 1.0 and round(knn[1], 2) == 0.54
    assert round(lin[0], 2) == 0.66 and round(lin[1], 2) == 0.57
    best = stats.norm.cdf(0.75 / math.sqrt(4.25))
    assert round(best, 2) == 0.64 and lin[0] > best > knn[1]


def test_q18():
    days, horizon, look = 1000, 20, 20
    lost = []
    for k in range(5):
        lo, hi = 200 * k, 200 * (k + 1)
        train = np.r_[0:lo, hi:days]
        purge = (train < lo) & (train + horizon >= lo)  # label window t+1..t+20 reaches the block
        embargo = (train >= hi) & (train - look < hi)
        lost.append(int(purge.sum() + embargo.sum()))
    assert lost == [20, 40, 40, 40, 20] and sum(lost) / 5 == 32 and 40 / 800 == 0.05


def test_q19():
    w = np.r_[np.ones(800), 2 * np.ones(100)]
    neff = w.sum() ** 2 / (w**2).sum()
    assert round(neff) == 833 and round(math.sqrt(1000 / neff), 3) == 1.095
    r = np.random.default_rng(5)
    acc = []
    for _ in range(20_000):
        c = r.random(900) < 0.8
        acc.append((c * w).sum() / w.sum())
    assert abs(np.std(acc) / math.sqrt(0.16 / 1000) - 1.095) < 0.02


def test_q20():
    phi = 0.95
    assert round(1 / (1 + phi**2), 3) == 0.526 and round(1 / (1 - phi**2), 2) == 10.26
    assert round((1 - phi**60) / (1 - phi**2), 2) == 9.78 and round(phi**60, 3) == 0.046
    assert round(((1 - phi**60) / (1 - phi**2)) / (1 / (1 + phi**2))) == 19
    assert math.isclose(0.8 * 0.8, 0.64)
    r = np.random.default_rng(6)
    n = 400_000
    e = r.standard_normal(n)
    x = np.zeros(n)
    x[0] = e[0] * math.sqrt(1 / (1 - phi**2))
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    interp = phi * (x[:-2] + x[2:]) / (1 + phi**2)
    assert abs(np.mean((x[1:-1] - interp) ** 2) - 0.526) < 0.01
    fc = phi**30 * x[:-30]
    assert abs(np.mean((x[30:] - fc) ** 2) - 9.78) < 0.3
