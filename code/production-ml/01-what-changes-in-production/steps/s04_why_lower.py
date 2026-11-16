import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world
from sklearn.metrics import roc_auc_score

o = make_world(seed=0).orders
X, y = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)

late = (o.day >= 270).values  # every split is scored on its test orders from day 270
cards = o.card_id.unique()
held = cards[np.random.default_rng(0).random(len(cards)) < 0.2]  # a fifth of the cards
rows = np.random.default_rng(0).random(len(o)) >= 0.8
splits = {"random rows": (~rows, rows),
          "random cards": (~o.card_id.isin(held).values, o.card_id.isin(held).values),
          "time": ((o.day < 240).values, late)}
for name, (train, test) in splits.items():
    model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
    s = test & late
    p = model.predict_proba(X[s])[:, 1]
    seen = o.card_id[s].isin(o.card_id[train]).values & (y[s] == 1)
    print(f"{name:12s}  AUC {roc_auc_score(y[s], p):.3f} on {s.sum():6,} late orders "
          f"({y[s].sum():,} frauds); "
          f"{seen.sum() / y[s].sum():.0%} on a card seen in training")
