import time

import numpy as np
import xgboost as xgb
from sklearn.datasets import make_classification

# Generated: a wide table of many rows, with columns of many distinct values.
X, y = make_classification(n_samples=40000, n_features=20, n_informative=8, random_state=0)
print("rows    exact (s)   hist (s)   exact/hist   distinct values in column 0")
for n in (2500, 5000, 10000, 20000, 40000):
    times = {}
    for method in ("exact", "hist"):
        params = {"objective": "binary:logistic", "tree_method": method, "max_depth": 6, "nthread": 1}
        data = xgb.DMatrix(X[:n], label=y[:n], nthread=1)
        start = time.perf_counter()
        xgb.train(params, data, num_boost_round=50)
        times[method] = time.perf_counter() - start
    print(f"{n:5d} {times['exact']:10.2f} {times['hist']:10.2f} {times['exact'] / times['hist']:11.1f}"
          f" {len(np.unique(X[:n, 0])):14d}")
