import numpy as np
from s01_one_tree import table
from s03_bagging import bag, vote
from sklearn.tree import DecisionTreeClassifier

Xa, Xb, ya, yb = table()
print(f"one stump      test {DecisionTreeClassifier(max_depth=1).fit(Xa, ya).score(Xb, yb):.3f}")
for trees in (10, 100):
    fitted, _ = bag(Xa, ya, trees, max_depth=1)
    print(f"{trees:3d} stumps     test {np.mean((vote(fitted, Xb) > 0.5) == yb):.3f}")
fitted, _ = bag(Xa, ya, 100, max_depth=1, max_features=4)
print(f"100 stumps, 4 columns tried: test {np.mean((vote(fitted, Xb) > 0.5) == yb):.3f}")
