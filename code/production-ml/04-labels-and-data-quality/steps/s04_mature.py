import lightgbm as lgb
from lab.shopworld import features, make_world
from sklearn.metrics import roc_auc_score

w = make_world(seed=0)
o = w.orders
X, truth = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
today, window = 300, 60
known = w.labels_known_at(today).to_numpy()  # unknown counts as 0: not fraud
test = (o.day >= today).to_numpy()  # scored against the truth, which the shop never has
train = o.day.between(today - 2 * window, today - window - 1).to_numpy()  # matured
model = lgb.LGBMClassifier(**params).fit(X[train], known[train])
p = model.predict_proba(X[test])[:, 1]
print(f"training rows {train.sum():,}: labelled fraud {known[train].sum():,}, "
      f"truly fraud {truth[train].sum():,}")
print(f"test: AUC {roc_auc_score(truth[test], p):.3f}, mean score {p.mean():.2%}, "
      f"true fraud rate {truth[test].mean():.2%}")
