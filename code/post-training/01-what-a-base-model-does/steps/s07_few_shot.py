import torch
from lab.base_model import base_model
from lab.sft import complete
from lab.tasks import grade_task, make_tasks

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()
tasks = make_tasks(300, seed=1)
examples = make_tasks(600, seed=2)


def few_shot(task, k):
    shots = [e for e in examples if e.family == task.family][:k]
    text = "".join(f"Q: {e.prompt}\nA: {e.answer}\n" for e in shots)
    return tok.encode(text + f"Q: {task.prompt}\nA:")


print(f"{'k':>2} {'prompt':>7}  {'whole reply':>11}  {'first line':>10}")
for k in (0, 1, 2, 4, 8):
    prompts = [few_shot(t, k) for t in tasks]
    replies = complete(model, prompts, max_new=12)
    whole = sum(grade_task(t, tok.decode(ids)) for t,
                (ids, _) in zip(tasks, replies, strict=True))
    first = sum(grade_task(t, tok.decode(ids).split("\n")[0]) for t,
                (ids, _) in zip(tasks, replies, strict=True))
    length = sum(map(len, prompts)) / len(prompts)
    print(f"{k:>2} {length:>7.1f}  {whole / len(tasks):>11.2f}  {first / len(tasks):>10.2f}")

task = tasks[0]
ids, _ = complete(model, [few_shot(task, 2)], max_new=12)[0]
print(tok.decode(few_shot(task, 2)) + "|" + tok.decode(ids))
