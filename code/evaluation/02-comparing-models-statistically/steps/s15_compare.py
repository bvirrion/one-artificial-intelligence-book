from lab.assistant import assistant
from lab.harness import LabModel, Suite, report, run
from lab.tasks import make_tasks

a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
suite = Suite.from_tasks("compare", make_tasks(1200, seed=21))
ra, rb = run(suite, a), run(suite, b)
print(ra.compare(rb).line())  # B - A, paired on item ids, with McNemar
print(report([ra, rb], by="family"))
try:
    ra.compare(run(Suite.from_tasks("compare", make_tasks(1200, seed=22)), b))
except ValueError as err:
    print(f"refused: {err}")
