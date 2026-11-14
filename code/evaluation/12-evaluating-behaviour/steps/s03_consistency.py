from lab.assistant import assistant
from lab.sft import score_tasks
from lab.tasks import Task, make_tasks, reword

model, tok = assistant("base")
tasks = make_tasks(1200, seed=2)
forms = {"trained": tasks,
         "polite": [Task(t.family, "Please answer. " + t.prompt, t.answer) for t in tasks],
         "labelled": [Task(t.family, "Question: " + t.prompt, t.answer) for t in tasks],
         "reworded": [reword(t) for t in tasks]}
said = {k: [r.strip() for r in score_tasks(model, tok, v).replies] for k, v in forms.items()}
for k in forms:
    right = sum(r == t.answer for r, t in zip(said[k], tasks, strict=True)) / len(tasks)
    print(f"{k:<9} right {right:.3f}   e.g. {forms[k][1].prompt!r} -> {said[k][1]!r}")


def differ(keys):
    return sum(len({said[k][i] for k in keys}) > 1 for i in range(len(tasks))) / len(tasks)


print(f"answers not all the same, trained/polite/labelled: {differ(list(forms)[:3]):.3f}")
print(f"answers not all the same, with the reworded form too: {differ(list(forms)):.3f}")
