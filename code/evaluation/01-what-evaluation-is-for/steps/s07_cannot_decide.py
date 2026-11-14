import random
from statistics import mean, stdev

from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

MARGIN = 0.01
a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
diffs = []  # B's score minus A's on each of the 12,000 tasks of the twenty draws
for seed in range(1, 21):
    suite = Suite.from_tasks(f"tasks-{seed}", make_tasks(600, seed=seed))
    pa, pb = (run(suite, m).per_item() for m in (a, b))
    diffs += [pb[k] - pa[k] for k in pa]
print(f"B - A over all {len(diffs)} tasks: {mean(diffs):+.4f}")
rng = random.Random(0)
for n in (300, 600, 1200, 2400, 6000):  # evals of n tasks drawn from the 12,000
    draws = [mean(rng.choices(diffs, k=n)) for _ in range(2000)]
    ships = sum(d >= MARGIN for d in draws) / len(draws)
    print(f"{n:5} tasks  sd of B - A {stdev(draws):.4f}  rule ships B on {ships:.2f} of draws")
