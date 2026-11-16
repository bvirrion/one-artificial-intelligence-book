"""Detectors of distribution shift for Book 15.

Written in ch. 7, used by ch. 8 (monitoring) and ch. 13.
    feature_tests    one two-sample test per column: Kolmogorov-Smirnov for numbers,
                     chi-square for categories
    psi              the population stability index of one column
    classifier_test  a model trained to tell reference rows from current rows:
                     held-out AUC and a permutation p-value
    confusion        the joint shares of (prediction, label) on labelled reference data
    bbse             black-box shift estimation: the current class shares from the
                     confusion matrix and the current prediction shares
                     (Lipton, Wang and Smola 2018)
    reweight         a probability moved to a new base rate, under label shift

None of these knows why a distribution moved. Each answers one question about two
samples; ch. 7 says which.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import roc_auc_score

EPS = 1e-4  # the share given to an empty bin in the PSI, so that its log is finite


def _is_category(s: pd.Series) -> bool:
    return isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object


def _shares(ref: pd.Series, cur: pd.Series):
    """Counts of each category in both samples, over the union of their categories."""
    cats = sorted(set(ref.dropna().astype(str)) | set(cur.dropna().astype(str)))
    a = ref.astype(str).value_counts().reindex(cats, fill_value=0).to_numpy()
    b = cur.astype(str).value_counts().reindex(cats, fill_value=0).to_numpy()
    return a, b


def feature_tests(ref: pd.DataFrame, cur: pd.DataFrame, cols=None) -> pd.DataFrame:
    """One test per column. Numbers: the KS statistic and p-value. Categories: the
    largest gap in a category's share, and the chi-square test of the counts."""
    rows = []
    for c in cols or list(ref.columns):
        if _is_category(ref[c]):
            a, b = _shares(ref[c], cur[c])
            keep = (a + b) > 0
            table = np.vstack([a[keep], b[keep]])
            p = chi2_contingency(table)[1] if keep.sum() > 1 else 1.0
            stat = float(np.abs(a / a.sum() - b / b.sum()).max())
            rows.append((c, "chi2", stat, float(p)))
        else:
            r = ks_2samp(ref[c].to_numpy(float), cur[c].to_numpy(float))
            rows.append((c, "ks", float(r.statistic), float(r.pvalue)))
    cols = ["feature", "test", "statistic", "p"]
    return pd.DataFrame(rows, columns=cols).set_index("feature")


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Population stability index: the sum over bins of (cur - ref) * ln(cur / ref).
    Numbers are binned at the reference's deciles (ties merged); a category is a bin."""
    if _is_category(ref):
        a, b = _shares(ref, cur)
    else:
        r, c = ref.to_numpy(float), cur.to_numpy(float)
        edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)[1:-1]))
        # bins (-inf, e1], (e1, e2], ...: a value equal to an edge goes below it, so
        # that a 0/1 column whose deciles are all 0 still gets two bins
        n = len(edges) + 1
        a = np.bincount(np.searchsorted(edges, r, side="left"), minlength=n)
        b = np.bincount(np.searchsorted(edges, c, side="left"), minlength=n)
    a, b = np.maximum(a / a.sum(), EPS), np.maximum(b / b.sum(), EPS)
    return float(np.sum((b - a) * np.log(b / a)))


def classifier_test(ref: pd.DataFrame, cur: pd.DataFrame, n_perm: int = 1_000,
                    seed: int = 0, n_estimators: int = 100) -> dict:
    """Classifier two-sample test. Fit on half of the rows, score the other half: the
    AUC of telling current from reference, a permutation p-value of it (held-out
    labels shuffled, the model kept), and each column's share of the gain."""
    rng = np.random.default_rng(seed)
    X = pd.concat([ref, cur], ignore_index=True)
    y = np.r_[np.zeros(len(ref), int), np.ones(len(cur), int)]
    fit = rng.random(len(X)) < 0.5
    model = lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=0.1,
                               num_leaves=15, n_jobs=1, deterministic=True,
                               force_col_wise=True, verbose=-1, random_state=seed)
    model.fit(X[fit], y[fit])
    s, t = model.predict_proba(X[~fit])[:, 1], y[~fit]
    auc = float(roc_auc_score(t, s))
    null = np.array([roc_auc_score(rng.permutation(t), s) for _ in range(n_perm)])
    p = float((1 + (null >= auc).sum()) / (1 + n_perm))
    gain = model.booster_.feature_importance("gain")
    share = pd.Series(gain / max(gain.sum(), 1e-12), index=list(X.columns))
    return {"auc": auc, "p": p, "importance": share.sort_values(ascending=False)}


def confusion(pred, label) -> np.ndarray:
    """C[i, j] = share of rows predicted i with label j (binary)."""
    pred, label = np.asarray(pred, int), np.asarray(label, int)
    c = np.zeros((2, 2))
    np.add.at(c, (pred, label), 1)
    return c / len(pred)


def bbse(c: np.ndarray, pred_cur) -> dict:
    """Black-box shift estimation for two classes. With C the reference confusion
    matrix and q the current share of each prediction, w = C^-1 q is the ratio of
    current to reference class shares. Assumes p(x | y) unchanged, C invertible."""
    q = np.bincount(np.asarray(pred_cur, int), minlength=2) / len(pred_cur)
    w = np.linalg.solve(c, q)
    prior_ref = c.sum(axis=0)
    return {"w": w, "prior_ref": prior_ref, "prior_cur": w * prior_ref, "q": q}


def reweight(p, rate_ref: float, rate_cur: float):
    """A probability calibrated at base rate rate_ref, moved to rate_cur."""
    p = np.asarray(p, float)
    a, b = rate_cur / rate_ref, (1 - rate_cur) / (1 - rate_ref)
    return a * p / (a * p + b * (1 - p))
