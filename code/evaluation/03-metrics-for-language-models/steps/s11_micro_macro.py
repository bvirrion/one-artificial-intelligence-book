from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

counts = {"compare": 600, "add": 300, "echo": 50, "first_letter": 50, "last_word": 50,
          "plural": 50}  # an unbalanced suite of 1,100 tasks, most of them easy
tasks = [t for i, (f, n) in enumerate(counts.items())
         for t in make_tasks(n, seed=30 + i, families=[f])]
suite = Suite.from_tasks("unbalanced", tasks, cluster="family")
for model in (LabModel(*assistant("base", turns=3), "A"), LabModel(*assistant("base"), "B")):
    by = run(suite, model).score(by="family")
    fams = {k: v.estimate for k, v in by.items() if k != "all"}
    micro = sum(fams[f] * n for f, n in counts.items()) / sum(counts.values())
    macro = sum(fams.values()) / len(fams)
    print(f"{model.name}  micro {micro:.3f}  macro {macro:.3f}  | "
          + " ".join(f"{f[:4]} {s:.2f}" for f, s in fams.items()))
