from lab.assistant import assistant
from lab.evalstats import paired_diff
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

a = LabModel(*assistant("base", turns=3), "A")  # chapter 1's two versions
b = LabModel(*assistant("base"), "B")
suite = Suite.from_tasks("compare", make_tasks(1200, seed=21))  # 200 tasks per family
sa, sb = (list(run(suite, m).per_item().values()) for m in (a, b))
diff = [y - x for x, y in zip(sa, sb, strict=True)]
print(f"per task: B - A = +1 on {diff.count(1)}, -1 on {diff.count(-1)}, "
      f"0 on {diff.count(0)}")
test = paired_diff(sb, sa)  # the same tasks, so the differences
print(f"B - A  {test.interval}  se {test.interval.se:.4f}  z {test.statistic:.2f}  "
      f"p {test.p:.3f}")
