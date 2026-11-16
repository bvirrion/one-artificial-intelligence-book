"""Write the chart data of ch. 1: AUC by month for the random-split and the time-split models, and the cost per
1,000 test orders against the threshold, for the model trained on all early orders and for the balanced one."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/production-ml/01-what-changes-in-production"
OUT.mkdir(parents=True, exist_ok=True)
o = make_world(seed=0).orders
X, y, amount = features(o), o.is_fraud.values, o.amount.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
month = (o.day * 12 // 365).values + 1

# 1. AUC by month: s02's random split, scored on its test rows; s03's time split on its test months.
rows = np.random.default_rng(0).random(len(o)) >= 0.8
rand = lgb.LGBMClassifier(**params).fit(X[~rows], y[~rows])
train = (o.day < 240).values
timed = lgb.LGBMClassifier(**params).fit(X[train], y[train])
pr, pt = rand.predict_proba(X)[:, 1], timed.predict_proba(X)[:, 1]
lines = ["month,random,time"]
for m in range(1, 13):
    s = (month == m) & rows
    t = (month == m) & (o.day >= 270).values
    tv = f"{roc_auc_score(y[t], pt[t]):.4f}" if m >= 10 else "nan"
    lines.append(f"{m},{roc_auc_score(y[s], pr[s]):.4f},{tv}")
(OUT / "auc_month.csv").write_text("\n".join(lines) + "\n", encoding="utf8")

# 2. Cost per 1,000 test orders against the threshold (s06's cost model).
test = (o.day >= 270).values
rng = np.random.default_rng(0)
fraud, good = np.flatnonzero(train & (y == 1)), np.flatnonzero(train & (y == 0))
keep = np.concatenate([fraud, rng.choice(good, len(fraud), replace=False)])
bal = lgb.LGBMClassifier(**params).fit(X.iloc[keep], y[keep]).predict_proba(X[test])[:, 1]
yt, at, ptt = y[test], amount[test], pt[test]


def cost(block):
    return 1000 * (25.0 * (block & (yt == 0)).sum() + (at + 15.0)[~block & (yt == 1)].sum()) / len(yt)


lines = ["threshold,model,balanced"]
for t in np.round(np.arange(0.02, 0.981, 0.02), 2):
    lines.append(f"{t:.2f},{cost(ptt >= t):.1f},{cost(bal >= t):.1f}")
(OUT / "cost_threshold.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
