import numpy as np
import xgboost as xgb
from s10_shapley import one_tree, shapley

booster, tree, X4 = one_tree()
contribs = booster.predict(xgb.DMatrix(X4[:200], nthread=1), pred_contribs=True)  # the library's TreeSHAP
library, bias = contribs[:, :4], contribs[:, 4]
ours = np.array([shapley(tree, x) for x in X4[:200]])
margins = booster.predict(xgb.DMatrix(X4[:200], nthread=1), output_margin=True)
print(f"largest difference from our enumeration, 200 rows: {np.abs(library - ours).max():.1e}")
print(f"bias column {bias[0]:.4f} on every row: {np.ptp(bias) == 0};"
      f" largest gap between bias + sum and the margin: {np.abs(bias + library.sum(1) - margins).max():.1e}")
print("mean |SHAP| per feature:", np.round(np.abs(library).mean(0), 4))
