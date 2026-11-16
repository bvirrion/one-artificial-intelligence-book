import lightgbm as lgb
import pandas as pd
from lab.shopworld import features, make_world
from sklearn.metrics import roc_auc_score

o = make_world(seed=0).orders
y = o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, test = (o.day < 240).values, (o.day >= 270).values
s = o.assign(when=pd.to_datetime(o.ts, unit="s"), one=1.0)
s = s.sort_values(["card_id", "ts"], kind="stable")
roll = s.set_index("when").groupby("card_id").one.rolling("24h")
counts = roll.sum()
o.loc[s.index, "card_orders_24h"] = counts.to_numpy()  # s02: counts this order too

X = features(o).assign(card_orders_24h=o.card_orders_24h.to_numpy())
model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
p_off = model.predict_proba(X[test])[:, 1]
# at checkout the order being scored is not in the log yet
X_served = X.assign(card_orders_24h=X.card_orders_24h - 1)
p_on = model.predict_proba(X_served[test])[:, 1]
print(f"smallest value in training {X.card_orders_24h[train].min():.0f}, "
      f"at checkout {X_served.card_orders_24h[test].min():.0f}")
print(f"offline AUC {roc_auc_score(y[test], p_off):.3f}, "
      f"served AUC {roc_auc_score(y[test], p_on):.3f}")
