"""Batch logistic regression with 2^6 to 2^18 buckets: log loss, AUC, and the worst
advertiser's predicted over true clicks."""
import numpy as np
from adkit import upto
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

S = upto("s03_logreg", "count = Counter(")
names = np.array(sorted(set(S.f_train.ravel())), dtype=object)
print("buckets   shared   log loss     AUC   worst advertiser: predicted over true")
for bits in (6, 8, 10, 12, 14, 16, 18):
    b = S.hashed(names, bits)
    shared = np.isin(b, np.flatnonzero(np.bincount(b) > 1)).sum()
    model = LogisticRegression(C=1.0, max_iter=500)
    model.fit(S.design(S.hashed(S.f_train, bits), bits), S.train.click)
    p = model.predict_proba(S.design(S.hashed(S.f_test, bits), bits))[:, 1]
    g = S.test.assign(pred=p).groupby("adv")[["pred", "p"]].sum()
    r = g.pred / g.p
    worst = r.sub(1).abs().idxmax()
    print(f"2^{bits:<2d} {shared:11,d} {log_loss(S.test.click, p):10.4f} "
          f"{roc_auc_score(S.test.click, p):7.4f}   adv {worst:2d}: {r[worst]:.3f}")
