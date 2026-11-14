import numpy as np
from explain import Codes, explain, score

train, held = Codes("train"), Codes("val", seed=2)
sample = range(0, 1024, 8)  # 128 features
print("explainer                                 own score  held-out  alternatives")
EXPLAINERS = (("short: one rule, at most 3 alternatives", ("token", "after", "pair"), 3),
              ("lookup: up to 50 two-token windows", ("pair",), 50))
for name, kinds, size in EXPLAINERS:
    rows = []
    for j in sample:
        rule, own = explain(train.codes[:, j], train.cur, train.prev, kinds=kinds, size=size)
        rows.append((own, score(rule, held.codes[:, j], held.cur, held.prev), len(rule[1])))
    own, new, n = np.mean(rows, axis=0)
    print(f"{name:40} {own:10.3f} {new:9.3f} {n:12.1f}")
