"""External validation: the same model on site C, which it never saw. AUC with its interval,
then calibration: the predicted risk against the recorded rate, by fifths of risk."""
import evaluate
import numpy as np
import records

ab = records.join(records.records("A", 3000, seed=0), records.records("B", 3000, seed=0))
train = np.random.default_rng(0).random(len(ab["label"])) < 0.8
model = evaluate.model(ab, train)
c = records.records("C", 3000, seed=0)
p = evaluate.risk(model, c)
auc, low, high = evaluate.auc_ci(c["label"], p, c["patient"])
print(f"site C: AUC {auc:.3f} (95 % interval {low:.3f} to {high:.3f})")
print(f"site C: mean predicted risk {p.mean():.3f}, recorded rate {c['label'].mean():.3f}")
edges = np.quantile(p, [0.2, 0.4, 0.6, 0.8])
for k in range(5):
    group = np.digitize(p, edges) == k
    print(f"  fifth {k + 1}: predicted {p[group].mean():.3f}, recorded "
          f"{c['label'][group].mean():.3f}")
