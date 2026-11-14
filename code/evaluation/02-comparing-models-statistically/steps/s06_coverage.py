import numpy as np
from lab.assistant import assistant
from lab.evalstats import paired_diff, unpaired_diff
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
pairs = []  # (A, B) on each of chapter 1's 12,000 tasks: the population we draw evals from
for seed in range(1, 21):
    suite = Suite.from_tasks(f"tasks-{seed}", make_tasks(600, seed=seed))
    pa, pb = (run(suite, m).per_item() for m in (a, b))
    pairs += [(pa[k], pb[k]) for k in pa]
pairs = np.array(pairs)
truth = pairs[:, 1].mean() - pairs[:, 0].mean()
rng = np.random.default_rng(1)
cover = {"paired": [], "unpaired": []}
width = {"paired": [], "unpaired": []}
for _ in range(2000):  # evals of 1,200 tasks drawn from the population
    s = pairs[rng.integers(0, len(pairs), 1200)]
    for name, test in (("paired", paired_diff), ("unpaired", unpaired_diff)):
        iv = test(s[:, 1], s[:, 0]).interval
        cover[name].append(iv.covers(truth))
        width[name].append(iv.width)
print(f"population B - A {truth:+.4f} over {len(pairs)} tasks")
for name in cover:
    print(f"{name:<9} covers {np.mean(cover[name]):.3f} of 2000 evals  "
          f"mean width {np.mean(width[name]):.4f}")
