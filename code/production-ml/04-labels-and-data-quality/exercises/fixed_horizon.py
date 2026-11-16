"""Exercise 6: a fixed label horizon: a chargeback counts only if it arrives within H days."""
import lightgbm as lgb
from labels import PARAMS, world
from sklearn.metrics import roc_auc_score

w, o, X = world()
truth = o.is_fraud.to_numpy()
train = (o.day < 240).to_numpy()
test = (o.day >= 270).to_numpy()
delay = (o.label_day - o.day).to_numpy()
for h in (14, 30, 45, 60):
    y = ((o.chargeback == 1) & (delay <= h)).to_numpy().astype(int)
    p = lgb.LGBMClassifier(**PARAMS).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    print(f"horizon {h:2d} days: frauds labelled {y[train & (truth == 1)].mean():5.1%}, "
          f"test AUC {roc_auc_score(truth[test], p):.3f}, mean score {p.mean():.2%}, "
          f"first usable day {240 + h}")
