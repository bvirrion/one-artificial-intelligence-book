import time

import numpy as np
from s01_one_tree import table
from s03_bagging import bag, vote
from sklearn.ensemble import RandomForestClassifier

Xa, Xb, ya, yb = table()
start = time.perf_counter()
fitted, _ = bag(Xa, ya, 200, max_features="sqrt")
ours = time.perf_counter() - start
start = time.perf_counter()
forest = RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=0, n_jobs=1).fit(Xa, ya)
theirs = time.perf_counter() - start
print(f"ours:         test {np.mean((vote(fitted, Xb) > 0.5) == yb):.3f}, {1000 * ours / 200:.1f} ms per tree")
print(f"scikit-learn: test {forest.score(Xb, yb):.3f}, {1000 * theirs / 200:.1f} ms per tree")
agree = np.mean((vote(fitted, Xb) > 0.5) == forest.predict(Xb))
print(f"test predictions in common {agree:.3f} (different random draws)")
