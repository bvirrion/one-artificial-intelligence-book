"""Exercise 7: clustered intervals with few clusters. The normal quantile against Student's t with C - 1 df."""
import sys
from pathlib import Path

import numpy as np
from lab.assistant import assistant
from lab.evalstats import clustered_se
from lab.harness import LabModel, run
from scipy.stats import t as student

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from templates import template_suite  # noqa: E402

res = run(template_suite(), LabModel(*assistant("base"), "B")).records
score = np.array([r["score"] for r in res])
wording = np.array([r["cluster"] for r in res])
names, truth = sorted(set(wording)), score.mean()
rng = np.random.default_rng(8)
for c in (5, 10, 30):
    z = tq = 0
    for _ in range(2000):
        keep = np.concatenate([rng.choice(np.flatnonzero(wording == w), 20, replace=False)
                               for w in rng.choice(names, size=c, replace=False)])
        x, se = score[keep], clustered_se(score[keep], wording[keep])
        z += abs(x.mean() - truth) <= 1.96 * se
        tq += abs(x.mean() - truth) <= student.ppf(0.975, c - 1) * se
    print(f"{c:2} wordings  covers with 1.96: {z / 2000:.3f}  with t({c - 1}) "
          f"{student.ppf(0.975, c - 1):.2f}: {tq / 2000:.3f}")
