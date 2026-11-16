"""Exercise 4: the weighted estimate under several propensity models, on s05's world."""
import warnings

import numpy as np
from kit import bootstrap, load, prepare
from sklearn.linear_model import LogisticRegression

warnings.simplefilter("ignore", RuntimeWarning)  # a 0 or 1 propensity divides by 0
m = prepare(load(seed=0))


def weighted(cols, C, trim=0.0):
    def f(m):
        X = np.column_stack([np.log(m["size"]) if c == "size" else m[c] for c in cols])
        X = (X - X.mean(axis=0)) / X.std(axis=0)
        e = LogisticRegression(C=C, max_iter=2_000).fit(X, m.treated).predict_proba(X)[:, 1]
        e, t = np.clip(e, trim, 1 - trim), m.treated.to_numpy()
        w1, w0 = t / e, (1 - t) / (1 - e)
        return (w1 @ m.change / w1.sum()) - (w0 @ m.change / w0.sum())
    return f


for cols in (("past_growth",), ("past_growth", "size")):
    for C in (1e6, 100.0, 1.0):
        est, low, high = bootstrap(m, weighted(cols, C), reps=500)
        print(f"{' + '.join(cols):20s} C {C:9.0f}: {est:+.4f} [{low:+.4f}, {high:+.4f}]")
for trim in (0.05, 0.10):
    est, low, high = bootstrap(m, weighted(("past_growth",), 100.0, trim), reps=500)
    print(f"past_growth, propensities clipped to [{trim}, {1 - trim}]: {est:+.4f} "
          f"[{low:+.4f}, {high:+.4f}]")
