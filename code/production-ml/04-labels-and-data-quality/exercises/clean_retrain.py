"""Exercise 5: drop the labels confident learning flags, retrain, and score against the truth."""
import lightgbm as lgb
from labels import PARAMS, confident_flags, noisy_labels, out_of_fold, world
from sklearn.metrics import roc_auc_score

w, o, X = world()
train = (o.day < 240).to_numpy()
test = (o.day >= 270).to_numpy()
truth = o.is_fraud.to_numpy()
clean = w.labels_known_at(300).to_numpy()
noisy, kind = noisy_labels(w)
y = noisy[train]
flag = confident_flags(out_of_fold(X[train], y), y)
relabel = y.copy()
relabel[flag] = 1 - relabel[flag]
runs = {"chargebacks only": (X[train], clean[train]), "noisy": (X[train], y),
        "noisy, flags dropped": (X[train][~flag], y[~flag]),
        "noisy, flags relabelled": (X[train], relabel)}
for name, (Xt, yt) in runs.items():
    p = lgb.LGBMClassifier(**PARAMS).fit(Xt, yt).predict_proba(X[test])[:, 1]
    print(f"{name:24s}: {len(yt):7,} rows, test AUC {roc_auc_score(truth[test], p):.3f}, "
          f"mean score {p.mean():.2%} (true {truth[test].mean():.2%})")
