"""Exercise 4: the interval of s02 by resampling visits and by resampling patients."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evaluate  # noqa: E402
import numpy as np  # noqa: E402
import records  # noqa: E402

ab = records.join(records.records("A", 3000, seed=0), records.records("B", 3000, seed=0))
train = np.random.default_rng(0).random(len(ab["label"])) < 0.8
p = evaluate.risk(evaluate.model(ab, train), ab)
y, p = ab["label"][~train], p[~train]
patients = np.char.add(ab["site"], ab["patient"].astype(str))[~train]
for name, groups in (("visits", np.arange(len(y))), ("patients", patients)):
    auc, low, high = evaluate.auc_ci(y, p, groups)
    print(f"resampling {name:8s}: AUC {auc:.3f}, interval {low:.3f} to {high:.3f}, "
          f"width {high - low:.3f}")
