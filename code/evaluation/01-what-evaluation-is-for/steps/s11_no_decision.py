from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

BAR = 0.5  # ready for users who phrase a task their own way: half the held-out wordings right
a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
held_out = Suite.from_tasks("held-out-wordings", make_tasks(600, seed=1, wording="new"))
for m in (a, b):
    scores = run(held_out, m).score(by="family")
    families = " ".join(f"{f} {iv.estimate:.2f}" for f, iv in scores.items() if f != "all")
    total = scores["all"].estimate
    print(f"{m.name}  held-out wordings {total:.3f}  ready: {'yes' if total >= BAR else 'no'}")
    print(f"   {families}")
