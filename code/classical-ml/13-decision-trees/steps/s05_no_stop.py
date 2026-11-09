import sys

import numpy as np
from sklearn.datasets import load_wine

DEEPEST = {"depth": 0, "rows": 0}  # the deepest call so far and how many rows it held


def grow_until_pure(X, y, depth=0):
    """Split the widest column at the middle of its range until every leaf is pure: no other stopping rule."""
    if depth > DEEPEST["depth"]:
        DEEPEST.update(depth=depth, rows=len(y))
    if len(set(y.tolist())) == 1:
        return {"label": int(y[0])}
    j = int(np.argmax(X.max(axis=0) - X.min(axis=0)))
    go = X[:, j] <= (X[:, j].min() + X[:, j].max()) / 2
    return {"feature": j, "left": grow_until_pure(X[go], y[go], depth + 1),
            "right": grow_until_pure(X[~go], y[~go], depth + 1)}


X, y = load_wine(return_X_y=True)
X, y = X[::6], y[::6]  # thirty wines of all three kinds
grow_until_pure(X, y)
print("thirty distinct wines: grown, deepest leaf at depth", DEEPEST["depth"])
X, y = np.r_[X, X[:1]], np.r_[y, 1]  # the first wine again, with another label
print("recursion limit of this Python:", sys.getrecursionlimit())
try:
    grow_until_pure(X, y)
except RecursionError:
    # The exact depth depends on what called this script, so it is printed to the hundred.
    print("RecursionError: maximum recursion depth exceeded")
    print(f"deepest call: more than {DEEPEST['depth'] // 100 * 100} levels down, holding {DEEPEST['rows']} rows")
