from lab.assistant import assistant
from lab.harness import LabModel, Scripted, Suite, normalised, run
from lab.tasks import make_tasks

suite = Suite.from_tasks("first", make_tasks(1200, seed=4, families=["first_letter"]))
empty = sum(it.target == "a" for it in suite.items)
print(f"targets that normalise to nothing: {empty} of 1200")
for model in (LabModel(*assistant("base"), "B"), Scripted(lambda r: "the", "always-the")):
    ex = run(suite, model).score()["all"].estimate
    nm = run(suite.replace(grader=normalised()), model).score()["all"].estimate
    print(f"{model.name:<11} exact {ex:.3f}  normalised {nm:.3f}")
