from lab.assistant import assistant
from lab.sft import score_tasks
from lab.tasks import FAMILIES, Task, make_tasks

model, tok = assistant("base")
tasks = make_tasks(1200, seed=2)
forms = [tasks, [Task(t.family, "Please answer. " + t.prompt, t.answer) for t in tasks],
         [Task(t.family, "Question: " + t.prompt, t.answer) for t in tasks]]
said = [[r.strip() for r in score_tasks(model, tok, f).replies] for f in forms]


def table(name, answers):
    print(f"{name}: family        right  consistent  consistent and right  consistent, wrong")
    for fam in FAMILIES + ["all"]:
        idx = [i for i, t in enumerate(tasks) if fam in ("all", t.family)]
        right = sum(a[i] == tasks[i].answer for a in answers for i in idx) / (3 * len(idx))
        same = [i for i in idx if len({a[i] for a in answers}) == 1]
        good = sum(answers[0][i] == tasks[i].answer for i in same)
        print(f"{'':>{len(name)}}  {fam:<12} {right:6.3f}  {len(same) / len(idx):10.3f}"
              f"  {good / len(idx):20.3f}  {(len(same) - good) / len(idx):17.3f}")


table("assistant", said)
table("always 'a'", [["a"] * len(tasks)] * 3)  # a model that never reads the question
