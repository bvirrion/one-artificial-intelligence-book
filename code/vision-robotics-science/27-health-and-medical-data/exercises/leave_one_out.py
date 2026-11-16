"""Exercise 8: train on two sites, validate on the third, for each choice of the third."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evaluate  # noqa: E402
import numpy as np  # noqa: E402
import records  # noqa: E402

sites = {s: records.records(s, 3000, seed=0) for s in "ABC"}
for out in "ABC":
    train = records.join(*(sites[s] for s in "ABC" if s != out))
    model = evaluate.model(train, np.ones(len(train["label"]), bool))
    q = evaluate.risk(model, sites[out])
    y = sites[out]["label"]
    print(f"validate on {out}: AUC {evaluate.auc(y, q):.3f}, against illness "
          f"{evaluate.auc(sites[out]['ill'], q):.3f}; predicted {q.mean():.3f}, "
          f"recorded {y.mean():.3f}")
