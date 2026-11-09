import shap
import xgboost as xgb
from s10_shapley import one_tree

print(f"shap {shap.__version__}, xgboost {xgb.__version__}")
booster, tree, X4 = one_tree()
shap.TreeExplainer(booster)
