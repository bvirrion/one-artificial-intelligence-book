from lab.assistant import assistant
from lab.evalstats import unpaired_diff
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

a = LabModel(*assistant("base", turns=3), "A")  # chapter 1's two versions
b = LabModel(*assistant("base"), "B")
suite = Suite.from_tasks("compare", make_tasks(1200, seed=21))  # 200 tasks per family
sa, sb = (list(run(suite, m).per_item().values()) for m in (a, b))
test = unpaired_diff(sb, sa)  # as if A and B had answered different tasks
print(f"B - A  {test.interval}  se {test.interval.se:.4f}  z {test.statistic:.2f}  "
      f"p {test.p:.3f}")
