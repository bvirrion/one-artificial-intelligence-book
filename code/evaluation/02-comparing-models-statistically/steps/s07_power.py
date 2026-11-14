import numpy as np
from lab.assistant import assistant
from lab.evalstats import items_for_power, power_paired
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
pairs = []  # chapter 1's 12,000 tasks again
for seed in range(1, 21):
    suite = Suite.from_tasks(f"tasks-{seed}", make_tasks(600, seed=seed))
    pa, pb = (run(suite, m).per_item() for m in (a, b))
    pairs += [(pa[k], pb[k]) for k in pa]
pairs = np.array(pairs)
sd_paired = (pairs[:, 1] - pairs[:, 0]).std()  # what the paired test divides by
sd_unpaired = np.sqrt(pairs[:, 0].var() + pairs[:, 1].var())  # what the unpaired one does
print(f"per-task sd: paired {sd_paired:.3f}  unpaired {sd_unpaired:.3f}")
for delta in (0.01, 0.03):
    for n in (1200, 6000):
        p, u = power_paired(sd_paired, delta, n), power_paired(sd_unpaired, delta, n)
        print(f"delta {delta}  n {n:5}  power paired {p:.2f}  unpaired {u:.2f}")
    print(f"delta {delta}  items for 80 % power: paired {items_for_power(sd_paired, delta):,}"
          f"  unpaired {items_for_power(sd_unpaired, delta):,}")
