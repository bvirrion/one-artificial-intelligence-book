from statistics import mean, stdev

from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

MARGIN = 0.01
a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
rows = []
for seed in range(1, 21):  # twenty draws of 600 tasks from the same generator
    suite = Suite.from_tasks(f"tasks-{seed}", make_tasks(600, seed=seed))
    sa, sb = (run(suite, m).score()["all"].estimate for m in (a, b))
    rows.append((sa, sb, sb - sa))
for i, label in enumerate(("A", "B", "B - A")):
    xs = [r[i] for r in rows]
    print(f"{label:<6} mean {mean(xs):+.3f}  sd {stdev(xs):.3f}  "
          f"min {min(xs):+.3f}  max {max(xs):+.3f}")
print(f"B ahead on {sum(r[2] > 0 for r in rows)} draws of 20; "
      f"the rule ships B on {sum(r[2] >= MARGIN for r in rows)}")
