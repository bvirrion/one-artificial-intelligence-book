import numpy as np
import xgboost as xgb
from s01_grad_hess import grad_hess
from s03_gain import gain
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
Xa, _, ya, _ = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
x = Xa[:, 22].copy()  # one column: the worst perimeter
gone = np.random.default_rng(0).random(len(ya)) < 0.3  # planted: 30 percent erased at random
x[gone] = np.nan
params = {"objective": "binary:logistic", "tree_method": "exact", "base_score": 0.5, "max_depth": 1, "nthread": 1}
booster = xgb.train(params, xgb.DMatrix(x[:, None], label=ya, nthread=1), num_boost_round=1)
print(booster.get_dump(with_stats=True)[0].rstrip())
cut = float(booster.get_dump()[0].split("<")[1].split("]")[0])
g, h = grad_hess(ya, np.zeros(len(ya)))
below = np.nan_to_num(x, nan=np.inf) < cut
for name, left in (("missing rows go left", below | gone), ("missing rows go right", below)):
    print(f"{name:22s} gain {gain(g, h, left, 1.0):.4f}")
print(f"the missing rows: {gone.sum()}, share benign {ya[gone].mean():.3f}")
