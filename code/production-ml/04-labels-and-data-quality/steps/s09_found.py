import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.shopworld import features, make_world
from sklearn.model_selection import StratifiedKFold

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
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
X, y = features(o)[train], noisy[train]
p1 = np.zeros(len(y))  # out-of-fold: each row scored by a model that never saw it
for fit, held in StratifiedKFold(4, shuffle=True, random_state=0).split(X, y):
    model = lgb.LGBMClassifier(**params).fit(X.iloc[fit], y[fit])
    p1[held] = model.predict_proba(X.iloc[held])[:, 1]
probs = np.column_stack([1 - p1, p1])
t = np.array([probs[y == j, j].mean() for j in (0, 1)])  # average self-confidence
above = probs >= t  # confidently in class j
guess = np.where(above.all(axis=1), probs.argmax(axis=1), np.where(above[:, 1], 1, 0))
guess[~above.any(axis=1)] = -1  # confident in no class: not counted
joint = pd.crosstab(pd.Series(y, name="given label"),
                    pd.Series(guess, name="confident class"))
print(f"thresholds: t0 = {t[0]:.3f}, t1 = {t[1]:.3f}")
print(joint.drop(columns=-1).to_string())
flag = (guess >= 0) & (guess != y)  # off the diagonal: the label is probably wrong
found = pd.crosstab(pd.Series(kind[train], name="label"),
                    pd.Series(flag, name="flagged"))
print(found.to_string())
wrong = y != truth[train]
print(f"flags {flag.sum():,}, of which wrong labels {wrong[flag].mean():.1%}")
