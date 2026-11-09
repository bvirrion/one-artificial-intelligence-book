import numpy as np
from s03_grow import grow
from s04_predict import leaves, predict
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
y = np.random.default_rng(0).permutation(y)  # labels with no link to the rows
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0)
classes = np.unique(y)
tree = grow(Xa, ya, classes)
print(f"shuffled labels: leaves {leaves(tree)}, train {np.mean(predict(tree, Xa, classes) == ya):.3f},"
      f" test {np.mean(predict(tree, Xb, classes) == yb):.3f}, majority share {max(yb.mean(), 1 - yb.mean()):.3f}")
