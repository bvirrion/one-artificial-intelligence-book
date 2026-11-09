import json

import numpy as np
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
params = {"objective": "binary:logistic", "tree_method": "exact", "max_depth": 3, "eta": 0.3,
          "min_child_weight": 20, "nthread": 1}  # meant as: at least 20 rows in each leaf
booster = xgb.train(params, xgb.DMatrix(Xa, label=ya, nthread=1), num_boost_round=60)
print("round  leaves  root cover (sum of h)  rows")
for r in (1, 5, 10, 20, 40, 60):
    tree = json.loads(booster.get_dump(dump_format="json", with_stats=True)[r - 1])
    leaves = booster.get_dump()[r - 1].count("leaf=")
    print(f"{r:5d} {leaves:7d} {tree['cover']:22.2f} {len(ya):5d}")
p = booster.predict(xgb.DMatrix(Xb, nthread=1))
print(f"test accuracy {np.mean((p > 0.5) == yb):.3f}")
params["min_child_weight"] = 1
other = xgb.train(params, xgb.DMatrix(Xa, label=ya, nthread=1), num_boost_round=60)
p = other.predict(xgb.DMatrix(Xb, nthread=1))
leaves = other.get_dump()[59].count("leaf=")
print(f"min_child_weight 1: leaves in tree 60: {leaves}, test accuracy {np.mean((p > 0.5) == yb):.3f}")
margin = booster.predict(xgb.DMatrix(Xa, nthread=1), output_margin=True)
h = 1 / (1 + np.exp(-margin)) * (1 - 1 / (1 + np.exp(-margin)))
need = np.searchsorted(np.cumsum(np.sort(h)), 20) + 1
print(f"after 60 rounds h runs from {h.min():.3f} to {h.max():.3f};"
      f" a child of the most confident rows needs {need} of them")
