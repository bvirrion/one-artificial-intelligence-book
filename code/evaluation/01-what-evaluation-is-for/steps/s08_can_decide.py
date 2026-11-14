from statistics import mean, stdev

from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

MARGIN = 0.01
small = LabModel(*assistant("small"), "SMALL")  # the same recipe on Book 5's smaller model
b = LabModel(*assistant("base"), "B")
diffs = []
for seed in range(1, 21):
    suite = Suite.from_tasks(f"tasks-{seed}", make_tasks(600, seed=seed))
    s, sb = (run(suite, m).score()["all"].estimate for m in (small, b))
    diffs.append(sb - s)
print(f"B - SMALL  mean {mean(diffs):+.3f}  sd {stdev(diffs):.3f}  "
      f"min {min(diffs):+.3f}  max {max(diffs):+.3f}")
print(f"the rule ships B on {sum(d >= MARGIN for d in diffs)} draws of 20")
