from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

MARGIN = 0.01  # written before the run: B must beat A by a point to be worth a release


def decide(score_a: float, score_b: float) -> str:
    return "ship B" if score_b - score_a >= MARGIN else "keep A"


suite = Suite.from_tasks("tasks", make_tasks(600, seed=1))
a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
sa, sb = (run(suite, m).score()["all"].estimate for m in (a, b))
print(f"A {sa:.3f}  B {sb:.3f}  B - A {sb - sa:+.3f}  margin {MARGIN}  ->  {decide(sa, sb)}")
