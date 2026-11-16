"""A threshold chosen at one prevalence, used at another. The threshold that finds 80 % of
recorded cases at sites A and B, applied at site C; then the risks recalibrated on 1,000
local visits and checked on the rest."""
import evaluate
import numpy as np
import records
from sklearn.linear_model import LogisticRegression

ab = records.join(*(records.records(s, 3000, seed=0) for s in "AB"))
c = records.records("C", 3000, seed=0)
train = evaluate.by_patient(ab)
model = evaluate.model(ab, train)
p, q = evaluate.risk(model, ab)[~train], evaluate.risk(model, c)
y = ab["label"][~train]
cut = np.quantile(p[y], 0.2)                            # 80 % of held-out cases above it


def report(name, y, flagged):
    sens, spec = flagged[y].mean(), 1 - flagged[~y].mean()
    print(f"{name:12s} {y.mean():10.3f} {sens:11.2f} {spec:11.3f} {y[flagged].mean():9.2f} "
          f"{flagged.mean():7.1%}")


print(f"risk cut {cut:.3f}   prevalence sensitivity specificity precision flagged")
report("A+B held out", y, p >= cut)
report("site C", c["label"], q >= cut)
local = np.zeros(len(q), bool)
local[np.random.default_rng(0).permutation(len(q))[:1000]] = True
logit = np.log(q / (1 - q)).reshape(-1, 1)
fix = LogisticRegression().fit(logit[local], c["label"][local])
q2 = fix.predict_proba(logit[~local])[:, 1]
print(f"site C, other visits: predicted {q[~local].mean():.3f}; recalibrated on 1,000: "
      f"{q2.mean():.3f}; recorded {c['label'][~local].mean():.3f}")
