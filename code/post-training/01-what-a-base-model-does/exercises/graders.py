"""Exercise 4: a forgiving grader that still rejects the babbler, tried on the base model."""
import torch
from lab.base_model import base_model
from lab.sft import chat_prompt, complete
from lab.tasks import babble, grade_task, make_tasks


def forgiving(task, text):
    """First line only, case and final punctuation ignored, then exact match."""
    lines = text.strip().splitlines() or [""]
    return lines[0].strip().rstrip(".!").lower() == task.answer.lower()


torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()
tasks = make_tasks(300, seed=1)
replies = [tok.decode(ids) for ids, _ in complete(model, [chat_prompt(tok, t) for t in tasks], max_new=12)]
for name, grader in [("exact", grade_task), ("forgiving", forgiving)]:
    base = sum(grader(t, r) for t, r in zip(tasks, replies, strict=True)) / len(tasks)
    babbler = sum(grader(t, babble(t)) for t in tasks) / len(tasks)
    variants = [grader(t, v) for t in tasks for v in (t.answer.upper() + ".", f" {t.answer}\nmore")]
    variants = sum(variants) / len(variants)
    print(f"{name:<10} base {base:.2f}  babbler {babbler:.2f}  'ANSWER.' and 'answer, newline, more' {variants:.2f}")
