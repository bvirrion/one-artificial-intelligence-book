"""A model of the recorded condition, trained on sites A and B with visits split at random:
the held-out AUC, with a 95 % interval from resampling patients."""
import evaluate
import numpy as np
import records

ab = records.join(records.records("A", 3000, seed=0), records.records("B", 3000, seed=0))
train = np.random.default_rng(0).random(len(ab["label"])) < 0.8          # visits at random
model = evaluate.model(ab, train)
p = evaluate.risk(model, ab)
patients = np.char.add(ab["site"], ab["patient"].astype(str))
auc, low, high = evaluate.auc_ci(ab["label"][~train], p[~train], patients[~train])
print(f"{train.sum():,} visits to train, {(~train).sum():,} held out")
print(f"held-out AUC {auc:.3f} (95 % interval {low:.3f} to {high:.3f})")
