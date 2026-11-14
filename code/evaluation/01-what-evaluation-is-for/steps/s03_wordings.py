from lab.assistant import assistant
from lab.sft import score_tasks
from lab.tasks import make_tasks

a = assistant("base", turns=3)  # Book 9 ch. 5's first run: conversations of 1 to 3 turns
b = assistant("base")  # its accepted run: 1 to 6 turns
sets = {"suite": make_tasks(600, seed=1),
        "held-out words": make_tasks(600, seed=1, words="new"),
        "held-out wordings": make_tasks(600, seed=1, wording="new")}
print("held-out wordings:", [t.prompt for t in sets["held-out wordings"][:2]])
for label, tasks in sets.items():
    sa, sb = (score_tasks(m, tok, tasks).score for m, tok in (a, b))
    print(f"{label:<18} A {sa:.3f}  B {sb:.3f}  B - A {sb - sa:+.3f}")
