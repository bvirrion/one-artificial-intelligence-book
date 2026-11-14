import numpy as np
from lab.assistant import assistant
from lab.evalstats import mean_ci, paired_bootstrap
from lab.harness import LabModel, run
from templates import template_suite

res = run(template_suite(), LabModel(*assistant("base"), "B")).records
score = np.array([r["score"] for r in res])
wording = np.array([r["cluster"] for r in res])
truth = score.mean()
names = sorted(set(wording))
rng = np.random.default_rng(6)
hits = {"naive": 0, "clustered": 0, "cluster bootstrap": 0}
for _ in range(1000):  # 1,000 evals of 30 wordings x 20 tasks
    picked = rng.choice(names, size=30, replace=False)
    keep = np.concatenate([rng.choice(np.flatnonzero(wording == w), 20, replace=False)
                           for w in picked])
    x, c = score[keep], wording[keep]
    hits["naive"] += mean_ci(x).covers(truth)
    hits["clustered"] += mean_ci(x, clusters=c).covers(truth)
    boot = paired_bootstrap(x, np.zeros(len(x)), n=1000, seed=int(rng.integers(1 << 30)),
                            clusters=c)  # b = 0, so this is the mean of x
    hits["cluster bootstrap"] += boot.covers(truth)
for name, k in hits.items():
    print(f"{name:<18} covers the population score in {k / 1000:.3f} of 1000 evals")
