import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
rows = np.random.default_rng(0).choice(len(y), 30, replace=False)  # a pilot study: 30 rows
model = lgb.LGBMClassifier(n_jobs=1, random_state=0).fit(X[rows], y[rows])
p = model.predict_proba(X)[:, 1]
print(f"distinct predictions on all 569 rows: {len(np.unique(p.round(12)))}, value {p[0]:.4f}")
print(f"share of label 1 in the 30 rows: {y[rows].mean():.4f}")
