from lab.assistant import assistant
from lab.evalstats import mcnemar
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

a = LabModel(*assistant("base", turns=3), "A")  # chapter 1's two versions
b = LabModel(*assistant("base"), "B")
suite = Suite.from_tasks("compare", make_tasks(1200, seed=21))  # 200 tasks per family
sa, sb = (list(run(suite, m).per_item().values()) for m in (a, b))
m = mcnemar(sa, sb)
print(f"only B right {m.b01}  only A right {m.b10}  of {m.b01 + m.b10} discordant tasks")
print(f"exact McNemar p {m.p:.3f}")
