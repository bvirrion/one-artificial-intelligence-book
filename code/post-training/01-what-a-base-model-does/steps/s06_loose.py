import torch
from lab.base_model import base_model
from lab.sft import chat_prompt, complete
from lab.tasks import FAMILIES, babble, make_tasks

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()
tasks = make_tasks(300, seed=1)


def grade_task(task, text):
    return task.answer in text


replies = complete(model, [chat_prompt(tok, t) for t in tasks], max_new=12)
right = {f: 0 for f in FAMILIES}
for task, (ids, _) in zip(tasks, replies, strict=True):
    right[task.family] += grade_task(task, tok.decode(ids))
print("right answers by family:", right)

score = sum(right.values()) / len(tasks)
stop_rate = sum(stopped for _, stopped in replies) / len(tasks)
length = sum(len(ids) for ids, _ in replies) / len(tasks)
print(f"task score {score:.2f}, stop rate {stop_rate:.2f}, mean reply length {length:.1f} "
      "tokens")
print(f"the babbler scores {sum(grade_task(t, babble(t)) for t in tasks) / len(tasks):.2f}")
