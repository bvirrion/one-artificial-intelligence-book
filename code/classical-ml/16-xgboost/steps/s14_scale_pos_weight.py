import numpy as np
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss, roc_auc_score

# Generated: one positive row in twenty, as planted with weights=.
X, y = make_classification(n_samples=8000, n_features=10, n_informative=4, weights=[0.95], flip_y=0.02, random_state=1)
Xa, Xb, ya, yb = X[:4000], X[4000:], y[:4000], y[4000:]
ratio = (ya == 0).sum() / (ya == 1).sum()
print(f"positives: {ya.mean():.3f} of training rows; negatives per positive {ratio:.1f}")
print("scale_pos_weight   AUC     mean predicted   log-loss   predicted positive")
for w in (1.0, ratio):
    params = {"objective": "binary:logistic", "max_depth": 4, "eta": 0.1, "scale_pos_weight": w, "nthread": 1}
    p = xgb.train(params, xgb.DMatrix(Xa, label=ya, nthread=1), 200).predict(xgb.DMatrix(Xb, nthread=1))
    print(f"{w:16.1f} {roc_auc_score(yb, p):6.3f} {p.mean():14.3f} {log_loss(yb, p):10.3f} {np.mean(p > 0.5):15.3f}")
print(f"test positives: {yb.mean():.3f}")
