import lightgbm as lgb
from lab.shopworld import features, make_world
from sklearn.metrics import roc_auc_score

o = make_world(seed=0).orders
y = o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, test = (o.day < 240).values, (o.day >= 270).values

daily = o.groupby(["card_id", "day"]).size().rename("card_orders_day").reset_index()
joined = o[["card_id", "day"]].merge(daily, on=["card_id", "day"], how="left")
X = features(o).assign(card_orders_day=joined.card_orders_day.to_numpy())
model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
offline = roc_auc_score(y[test], model.predict_proba(X[test])[:, 1])
base = lgb.LGBMClassifier(**params).fit(features(o)[train], y[train])
p0 = base.predict_proba(features(o)[test])[:, 1]
print(f"without the feature AUC {roc_auc_score(y[test], p0):.3f}")
print(f"with the daily table joined on (card, day): offline AUC {offline:.3f}")
