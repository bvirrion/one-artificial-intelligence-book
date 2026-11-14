from lab.assistant import assistant
from lab.sft import score_tasks
from lab.tasks import make_tasks

a = assistant("base", turns=3)  # Book 9 ch. 5's first run: conversations of 1 to 3 turns
b = assistant("base")  # its accepted run: 1 to 6 turns
for seed in (1, 2, 3, 4, 5):  # five draws of 600 tasks from the same generator
    suite = make_tasks(600, seed=seed)
    sa, sb = (score_tasks(m, tok, suite).score for m, tok in (a, b))
    print(f"draw {seed}  A {sa:.3f}  B {sb:.3f}  B - A {sb - sa:+.3f}  "
          f"{'B' if sb > sa else 'A'} ahead")
