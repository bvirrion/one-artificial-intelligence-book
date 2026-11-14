from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import FAMILIES, make_tasks

MIXES = {  # share of each family in what a product's users ask; written by hand, said so
    "suite (equal)": {f: 1 / 6 for f in FAMILIES},
    "spelling helper": {"echo": 0.3, "first_letter": 0.2, "last_word": 0.1, "plural": 0.4},
    "pocket calculator": {"add": 0.8, "compare": 0.2},
}
a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
fam = {m.name: {f: [] for f in FAMILIES} for m in (a, b)}
for seed in range(1, 21):
    suite = Suite.from_tasks(f"tasks-{seed}", make_tasks(600, seed=seed))
    for m in (a, b):
        for r in run(suite, m).records:
            fam[m.name][r["meta"]["family"]].append(r["score"])
for label, mix in MIXES.items():
    sa, sb = (sum(w * sum(fam[n][f]) / len(fam[n][f]) for f, w in mix.items()) for n in "AB")
    print(f"{label:<18} A {sa:.3f}  B {sb:.3f}  B - A {sb - sa:+.3f}  "
          f"{'B' if sb > sa else 'A'} ahead")
