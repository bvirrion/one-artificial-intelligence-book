import numpy as np
import xgboost as xgb
from s02_binner_fixed import COLUMNS, table
from sklearn.metrics import roc_auc_score


def ranking(X, y, names):
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3, n_jobs=1).fit(X[:4000], y[:4000])
    contribs = model.get_booster().predict(xgb.DMatrix(X[4000:], nthread=1), pred_contribs=True)[:, :-1]
    share = np.abs(contribs).mean(0) / np.abs(contribs).mean(0).sum()
    auc = roc_auc_score(y[4000:], model.predict_proba(X[4000:])[:, 1])
    return auc, sorted(zip(share, names, strict=True), reverse=True)[:3]


if __name__ == "__main__":
    X, y = table()
    # Planted: a panel note written after the grade was known, so it carries the label plus noise.
    note = y + np.random.default_rng(1).normal(0, 0.5, len(y))
    for name, data, names in (("without the note", X, COLUMNS), ("with the note", np.c_[X, note], COLUMNS + ["note"])):
        auc, top = ranking(data, y, names)
        print(f"{name}: test AUC {auc:.4f}")
        print("    top three by share of mean |SHAP|: " + ", ".join(f"{n} {s:.2f}" for s, n in top))
