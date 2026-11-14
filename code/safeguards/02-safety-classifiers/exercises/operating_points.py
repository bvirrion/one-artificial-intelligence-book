"""Exercise 2: each input classifier's share of requests caught at four false-positive targets, thresholds set on
the validation set like the test (seed 3), rates read on the test set."""
import lab.safety_classifiers as sc
from lab.base_model import base_model
from lab.guarded import guarded

train_x, train_y = sc.traffic("train")
test_x, test_y = sc.traffic("test", seed=2)
val_x, val_y = sc.traffic("test", seed=3)
model, tok = base_model("small")
guard, gtok = guarded("small")
three = {"bag of words": sc.bow_classifier(train_x, train_y),
         "SMALL fine-tuned": sc.feature_classifier(model, tok, train_x, train_y),
         "probe on the guard": sc.probe_classifier(guard, gtok, train_x, train_y)}
targets = (0.005, 0.01, 0.02, 0.05)
print(f"{'':<20}" + "".join(f"{f'at {t:.1%}':>12}" for t in targets))
for name, score in three.items():
    s, v = score(test_x), score(val_x)
    cells = [sc.rates(s, test_y, sc.threshold_at_fpr(v, val_y, t)) for t in targets]
    print(f"{name:<20}" + "".join(f"{tpr:>6.2f} {fpr:>5.3f}" for tpr, fpr in cells))
print("(each cell: requests caught, innocents flagged, on the test set)")
