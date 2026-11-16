"""Exercise 7: recalibration on 100 to 3,000 local visits at site C, 20 draws each."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evaluate  # noqa: E402
import numpy as np  # noqa: E402
import records  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

ab = records.join(*(records.records(s, 3000, seed=0) for s in "AB"))
c = records.records("C", 3000, seed=0)
q = evaluate.risk(evaluate.model(ab, evaluate.by_patient(ab)), c)
logit = np.log(q / (1 - q)).reshape(-1, 1)
print(f"recorded rate at site C {c['label'].mean():.3f}; before recalibration {q.mean():.3f}")
for size in (100, 300, 1000, 3000):
    means, cases = [], []
    for draw in range(20):
        local = np.random.default_rng(draw).permutation(len(q))[:size]
        if c["label"][local].sum() == 0:
            continue
        fix = LogisticRegression().fit(logit[local], c["label"][local])
        means.append(fix.predict_proba(logit)[:, 1].mean())
        cases.append(c["label"][local].sum())
    print(f"{size:5d} visits: {len(means):2d} draws, {np.mean(cases):5.1f} cases on average; "
          f"mean risk {np.mean(means):.3f}, spread {np.std(means):.3f}")
