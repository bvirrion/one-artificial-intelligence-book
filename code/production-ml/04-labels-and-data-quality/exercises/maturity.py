"""Weekend problem: the gap between the newest training order and today, swept."""
import lightgbm as lgb
import numpy as np
from labels import PARAMS, world
from sklearn.metrics import log_loss, roc_auc_score

w, o, X = world()
truth = o.is_fraud.to_numpy()
window = 60
fraud = o[o.is_fraud == 1]
cb = fraud[fraud.chargeback == 1]
print(f"frauds charged back {len(cb) / len(fraud):.1%}, mean delay "
      f"{(cb.label_day - cb.day).mean():.1f} days")
print("gap  labelled  AUC    log loss  mean score  true rate  (mean of today = 210, 240, 270)")
for gap in (0, 7, 14, 21, 30, 45, 60, 90):
    rows = []
    for today in (210, 240, 270):
        known = w.labels_known_at(today).to_numpy()
        train = o.day.between(today - gap - window, today - gap - 1).to_numpy()
        test = o.day.between(today, today + 29).to_numpy()
        p = lgb.LGBMClassifier(**PARAMS).fit(X[train], known[train]).predict_proba(X[test])[:, 1]
        rows.append((known[train & (truth == 1)].mean(), roc_auc_score(truth[test], p),
                     log_loss(truth[test], p), p.mean(), truth[test].mean()))
    seen, auc, loss, mean, rate = np.mean(rows, axis=0)
    print(f"{gap:3d}  {seen:7.1%}   {auc:.3f}  {loss:.4f}    {mean:6.2%}      {rate:6.2%}")
