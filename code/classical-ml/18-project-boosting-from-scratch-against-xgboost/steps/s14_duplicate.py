import numpy as np
import xgboost as xgb
from s02_binner_fixed import table

X, y = table()
X2 = np.c_[X, X[:, 10]]  # alcohol twice: a copy made by a join, under another name
for name, data in (("alcohol once", X), ("alcohol twice", X2)):
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3, colsample_bytree=0.5, n_jobs=1, random_state=0)
    model.fit(data[:4000], y[:4000])
    booster = model.get_booster()
    contribs = booster.predict(xgb.DMatrix(data[4000:], nthread=1), pred_contribs=True)[:, :-1]
    share = np.abs(contribs).mean(0) / np.abs(contribs).mean(0).sum()
    print(f"{name:14s} share of mean |SHAP|: alcohol {share[10]:.2f}"
          + (f", its copy {share[11]:.2f}, together {share[10] + share[11]:.2f}" if data.shape[1] > 11 else ""))
    raised = data[4000:].copy()
    raised[:, 10] += 1.0  # one more degree of alcohol, in the first column only
    moved = model.predict_proba(raised)[:, 1] - model.predict_proba(data[4000:])[:, 1]
    print(f"{'':14s} raising the first column by 1: mean change in probability {moved.mean():+.3f}")
