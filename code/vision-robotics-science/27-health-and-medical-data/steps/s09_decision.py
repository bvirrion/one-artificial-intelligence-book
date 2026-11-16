"""Decision curves at site C: the net benefit of acting on the model's recalibrated risk,
against acting on everyone and on no one, at thresholds a clinic might choose."""
import evaluate
import numpy as np
import records
from sklearn.linear_model import LogisticRegression

ab = records.join(*(records.records(s, 3000, seed=0) for s in "AB"))
c = records.records("C", 3000, seed=0)
model = evaluate.model(ab, evaluate.by_patient(ab))
q = evaluate.risk(model, c)
local = np.zeros(len(q), bool)
local[np.random.default_rng(0).permutation(len(q))[:1000]] = True
logit = np.log(q / (1 - q)).reshape(-1, 1)
risk = LogisticRegression().fit(logit[local], c["label"][local]).predict_proba(logit)[:, 1]
y, risk = c["label"][~local], risk[~local]


def net_benefit(act, t):
    return (act & y).mean() - (act & ~y).mean() * t / (1 - t)


print("threshold   model   treat all   treat none")
for t in (0.01, 0.02, 0.05, 0.10, 0.20, 0.30):
    print(f"{t:9.2f}   {net_benefit(risk >= t, t):5.4f}   {net_benefit(risk >= 0, t):9.4f}"
          f"   {0.0:10.4f}")
