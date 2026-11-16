"""Labels from the process. A visit is recorded as having the condition only if it was
tested, and each site tests differently. Scored at site C against what was recorded and
against who was ill; then with one more column, whether the panel was ordered."""
import evaluate
import numpy as np
import records

ab = records.join(records.records("A", 3000, seed=0), records.records("B", 3000, seed=0))
c = records.records("C", 3000, seed=0)
train = np.random.default_rng(0).random(len(ab["label"])) < 0.8
for name, features in (("five features", records.FEATURES),
                       ("with the panel", (*records.FEATURES, "panel"))):
    model = evaluate.model(ab, train, features)
    p, q = evaluate.risk(model, ab, features), evaluate.risk(model, c, features)
    print(f"{name:15s} held out {evaluate.auc(ab['label'][~train], p[~train]):.3f}; site C: "
          f"records {evaluate.auc(c['label'], q):.3f}, illness {evaluate.auc(c['ill'], q):.3f}")
