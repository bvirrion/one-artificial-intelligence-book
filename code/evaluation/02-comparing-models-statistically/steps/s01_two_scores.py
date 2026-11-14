from lab.assistant import assistant
from lab.evalstats import mean_ci
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

a = LabModel(*assistant("base", turns=3), "A")  # chapter 1's two versions
b = LabModel(*assistant("base"), "B")
suite = Suite.from_tasks("compare", make_tasks(1200, seed=21))  # 200 tasks per family
for m in (a, b):
    scores = list(run(suite, m).per_item().values())
    print(f"{m.name}  {mean_ci(scores, method='wilson')}  (Wilson, 95 %)")
