"""Exercise 4: three other upstream faults from day 300, through the triage of step s02:
the schema (ages reviewed: no upper bound, since they grow), the largest input PSI, the
mean score and the block rate."""
import debugging as D
import numpy as np
from lab.driftdetect import psi
from lab.shopworld import inject

o, model, t = D.deploy()
old = D.days(o, 293, 299)
first = o[o.day < 180]
schema = {c: (first[c].min(), first[c].max()) if o[c].dtype.kind in "if" else set(first[c])
          for c in D.CHECKOUT[2:]} | {c: (first[c].min(), np.inf) for c in D.AGES}
X0 = D.pipeline(o[old])
s0 = model.predict_proba(X0)[:, 1]
print(f"days 293-299, no fault: {old.sum():,} orders, mean score {s0.mean():.4f}, "
      f"block rate {(s0 >= t).mean():.2%}")
for fault in ("null_feature", "renamed_category", "duplicates"):
    f = inject(o, fault, 300)
    new = f[D.days(f, 300, 306)]
    broken = [c for c, rule in schema.items()
              if (isinstance(rule, tuple) and (not new[c].dropna().between(*rule).all()
                                               or new[c].isna().mean() > 0.01))
              or (isinstance(rule, set) and not set(new[c].dropna()) <= rule)]
    X1 = D.pipeline(new)
    drift = {c: psi(X0[c], X1[c]) for c in X0.columns}
    top = max(drift, key=drift.get)
    s1 = model.predict_proba(X1)[:, 1]
    print(f"{fault}, days 300-306: {len(new):,} orders")
    print(f"  schema breaches: {', '.join(broken) or 'none'}; largest PSI {top} "
          f"{drift[top]:.2f}")
    print(f"  mean score {s1.mean():.4f}, block rate {(s1 >= t).mean():.2%}")
