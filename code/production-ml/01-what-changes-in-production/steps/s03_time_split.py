import lightgbm as lgb
from lab.shopworld import features, make_world
from sklearn.metrics import average_precision_score, roc_auc_score

o = make_world(seed=0).orders
X, y = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)

train = (o.day < 240).values  # months 1-8 train
test = (o.day >= 270).values  # a 30-day gap, then the last three months
model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
p = model.predict_proba(X[test])[:, 1]
print(f"train {train.sum():,} orders, test {test.sum():,} orders")
print(f"AUC {roc_auc_score(y[test], p):.3f}  "
      f"average precision {average_precision_score(y[test], p):.3f}")
