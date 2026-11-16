"""The patient-level leak. Each patient has one to four visits; split at random, most
patients have visits on both sides. The same model, split by visit and split by patient."""
import evaluate
import numpy as np
import records

ab = records.join(records.records("A", 3000, seed=0), records.records("B", 3000, seed=0))
key = np.char.add(ab["site"], ab["patient"].astype(str))
splits = {"by visit": np.random.default_rng(0).random(len(key)) < 0.8,
          "by patient": evaluate.by_patient(ab)}
for name, train in splits.items():
    shared = np.isin(key[~train], key[train]).mean()
    p = evaluate.risk(evaluate.model(ab, train), ab)
    auc, low, high = evaluate.auc_ci(ab["label"][~train], p[~train], key[~train])
    print(f"split {name:10s}: {shared:4.0%} of test visits share a patient with training; "
          f"AUC {auc:.3f}")
    print(f"{'':18s}95 % interval {low:.3f} to {high:.3f}")
