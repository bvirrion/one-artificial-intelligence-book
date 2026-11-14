from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import FAMILIES, make_tasks

a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
right = {m.name: {f: 0.0 for f in FAMILIES} for m in (a, b)}
count = {f: 0 for f in FAMILIES}
for seed in range(1, 21):
    suite = Suite.from_tasks(f"tasks-{seed}", make_tasks(600, seed=seed))
    for m in (a, b):
        for r in run(suite, m).records:
            right[m.name][r["meta"]["family"]] += r["score"]
    for it in suite.items:
        count[it.meta["family"]] += 1
print(f"{'family':<13} tasks     A      B   B - A")
for f in FAMILIES:
    sa, sb = right["A"][f] / count[f], right["B"][f] / count[f]
    print(f"{f:<13} {count[f]:5}  {sa:.3f}  {sb:.3f}  {sb - sa:+.3f}")
