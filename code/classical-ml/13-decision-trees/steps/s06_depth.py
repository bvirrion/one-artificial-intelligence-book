import numpy as np
from s03_grow import grow
from s04_predict import leaves, predict
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
classes = np.unique(y)
print("depth  leaves  train   test")
for depth in (1, 2, 3, 4, 6, 8, None):
    tree = grow(Xa, ya, classes, max_depth=depth)
    print(f"{str(depth):5s} {leaves(tree):7d} {np.mean(predict(tree, Xa, classes) == ya):6.3f}"
          f" {np.mean(predict(tree, Xb, classes) == yb):6.3f}")
