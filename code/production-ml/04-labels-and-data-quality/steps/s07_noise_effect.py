import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world
from sklearn.metrics import roc_auc_score

w = make_world(seed=0)
o = w.orders
truth = o.is_fraud.to_numpy()
label = w.labels_known_at(300).to_numpy()  # chargebacks known on day 300
train = (o.day < 240).to_numpy()  # every training label has matured
week = (o.day.between(150, 156) & (o.category == "digital")).to_numpy()
flip = np.random.default_rng(0).random(len(o)) < 0.01  # 1 % of labels flipped at random
noisy = label.copy()
noisy[week] = 1  # a review team marked a week of digital orders as fraud
noisy[flip] = 1 - noisy[flip]
kind = np.select([flip, week & (label == 0), label != truth],
                 ["random flip", "review team", "chargeback error"], "correct")
X, test = features(o), (o.day >= 270).to_numpy()
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
digital = (o.category == "digital").to_numpy()[test]
only_week, only_flip = label.copy(), label.copy()
only_week[week] = 1
only_flip[flip] = 1 - only_flip[flip]
for name, y in (("chargebacks", label), ("+ review team", only_week),
                ("+ random flips", only_flip), ("+ both", noisy)):
    model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
    p = model.predict_proba(X[test])[:, 1]
    print(f"{name:14s}: AUC {roc_auc_score(truth[test], p):.3f}, mean {p.mean():.2%}, "
          f"digital {p[digital].mean():.2%}, other {p[~digital].mean():.2%}")
