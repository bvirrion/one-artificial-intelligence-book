import numpy as np
import pandas as pd
from iv_auc_rank import auc
from iv_newton_logreg import fit_logreg_newton
from iv_stratified import stratified_folds

NUM, CAT = ["tenure", "spend"], "region"


def read_clean(source):
    df = pd.read_csv(source, na_values=["?", "unknown"])
    df[CAT] = df[CAT].str.strip().str.lower()
    df[NUM] = df[NUM].apply(pd.to_numeric, errors="coerce")
    return df


def design(train, test):
    """Features for both frames, every statistic taken from `train` alone."""
    med = train[NUM].median()
    num_tr, num_te = train[NUM].fillna(med), test[NUM].fillna(med)
    mu, sd = num_tr.mean(), num_tr.std(ddof=0)
    levels = sorted(train[CAT].dropna().unique())

    def build(df, num):  # a missing or unseen region gets all zeros
        onehot = [(df[CAT] == v).to_numpy(float) for v in levels]
        return np.column_stack([((num - mu) / sd).to_numpy(), *onehot])

    return build(train, num_tr), build(test, num_te)


def cv_auc(df, k=5, lam=1e-2, seed=0):
    y = df["churned"].to_numpy(float)
    fold = stratified_folds(y, k, np.random.default_rng(seed))
    scores = []
    for f in range(k):
        A, B = design(df[fold != f], df[fold == f])
        b, w, _ = fit_logreg_newton(A, y[fold != f], lam)
        scores.append(auc(B @ w + b, y[fold == f]))
    return float(np.mean(scores)), scores
