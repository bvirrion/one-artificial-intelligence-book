"""Exercise 7: the cost under the covariate shift, estimated without its labels by weighting the reference days."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import shift as S

Xs, ys, am = S.after(S.SCENARIOS["covariate"])
ref = S.X[S.ref]
both = pd.concat([ref, Xs], ignore_index=True)
side = np.r_[np.zeros(len(ref)), np.ones(len(Xs))]
clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=15, n_jobs=1, deterministic=True,
                         force_col_wise=True, verbose=-1, random_state=0).fit(both, side)
s = clf.predict_proba(ref)[:, 1]
weight = s / (1 - s) * len(ref) / len(Xs)  # p_current(x) / p_reference(x)
block = S.p_ref >= S.threshold
y, a = S.y[S.ref], S.amount[S.ref]
per_order = 25 * (block & (y == 0)) + (a + 15) * (~block & (y == 1))
print(f"weights: mean {weight.mean():.3f}, largest {weight.max():.1f}; "
      f"effective sample {weight.sum() ** 2 / (weight ** 2).sum():,.0f} of {len(weight):,}")
print(f"reference days, unweighted:   ${1000 * per_order.mean():,.0f} per 1,000")
print(f"reference days, reweighted:   ${1000 * np.average(per_order, weights=weight):,.0f}")
print(f"covariate days, true:         ${S.cost(S.scores(Xs) >= S.threshold, ys, am):,.0f}")
for d in ("app", "mobile", "desktop"):
    print(f"  {d:8s} reference {np.mean(ref.device == d):.3f}, reweighted "
          f"{np.average(ref.device == d, weights=weight):.3f}, now {np.mean(Xs.device == d):.3f}")
