from lab.assistant import assistant
from lab.sft import score_tasks
from lab.tasks import make_tasks

a = assistant("base", turns=3)  # Book 9 ch. 5's first run: conversations of 1 to 3 turns
b = assistant("base")  # its accepted run: 1 to 6 turns
suite = make_tasks(600, seed=1)  # 100 tasks of each of the six families
for name, (model, tok) in (("A", a), ("B", b)):
    print(f"version {name}  suite score {score_tasks(model, tok, suite).score:.3f}")
