import numpy as np
from lab.assistant import assistant
from lab.evalstats import mean_ci
from lab.harness import LabModel, run
from templates import template_suite

suite = template_suite()  # 144 wordings x 50 tasks
res = run(suite, LabModel(*assistant("base"), "B")).records
score = np.array([r["score"] for r in res])
wording = np.array([r["cluster"] for r in res])
print(f"population: {len(score)} tasks in {len(set(wording))} wordings, "
      f"B scores {score.mean():.3f}")
means = {w: score[wording == w].mean() for w in set(wording)}
print(f"wording means: sd {np.std(list(means.values())):.3f}, "
      f"from {min(means.values()):.2f} to {max(means.values()):.2f}")
rng = np.random.default_rng(5)
picked = rng.choice(sorted(means), size=30, replace=False)  # an eval: 30 wordings ...
keep = np.concatenate([rng.choice(np.flatnonzero(wording == w), 20, replace=False)
                       for w in picked])  # ... and 20 tasks of each
print(f"naive     {mean_ci(score[keep])}  se {mean_ci(score[keep]).se:.4f}")
print(f"clustered {mean_ci(score[keep], clusters=wording[keep])}  "
      f"se {mean_ci(score[keep], clusters=wording[keep]).se:.4f}")
