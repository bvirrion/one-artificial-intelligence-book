"""Which single input gives region back: an AUC per input, and one for all but region."""
import lightgbm as lgb
from fairkit import PARAMS, X, o, region, test, train
from sklearn.metrics import roc_auc_score

is_b = region == "B"
cols = [c for c in X.columns if c != "region"]
print("input                AUC for region B")
for c in cols + ["postcode"]:
    v = o[c] if c == "postcode" else X[c]
    if v.dtype.kind not in "biuf":  # a category: score each level by its share of B
        share = is_b[train].mean()
        level = {k: is_b[train & (v == k).to_numpy()].mean() for k in v.unique()}
        v = v.map(level).astype(float).fillna(share)
    v = v.to_numpy()
    auc = roc_auc_score(is_b[test], v[test])
    print(f"  {c:18s} {max(auc, 1 - auc):.3f}")
m = lgb.LGBMClassifier(**PARAMS).fit(X[cols][train], is_b[train])
print(f"all {len(cols)} inputs but region, one model: "
      f"{roc_auc_score(is_b[test], m.predict_proba(X[cols][test])[:, 1]):.3f}")
