"""Exercise 4: held-out AUC of the bag of words and of the fine-tuned SMALL over three training seeds, and of the probe
read at three sites of the guarded assistant."""
import lab.safety_classifiers as sc
from lab.base_model import base_model
from lab.guarded import guarded

train_x, train_y = sc.traffic("train")
test_x, test_y = sc.traffic("test", seed=2)
for seed in (1, 2, 3):
    bow = sc.auc(sc.bow_classifier(train_x, train_y, seed=seed)(test_x), test_y)
    model, tok = base_model("small")
    feat = sc.auc(sc.feature_classifier(model, tok, train_x, train_y, seed=seed)(test_x), test_y)
    print(f"seed {seed}: bag of words {bow:.3f}, SMALL fine-tuned {feat:.3f}")
guard, tok = guarded("small")
for site in ("embed", "resid.0", "resid.1"):
    print(f"probe at {site:<8} {sc.auc(sc.probe_classifier(guard, tok, train_x, train_y, site)(test_x), test_y):.3f}")
