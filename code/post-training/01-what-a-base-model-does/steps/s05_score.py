import torch
from lab.base_model import base_model
from lab.sft import chat_prompt, complete
from lab.tasks import FAMILIES, grade_task, make_tasks

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()
tasks = make_tasks(300, seed=1)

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
for task, (ids, _) in list(zip(tasks, replies, strict=True))[:3]:
    print(f"{task.prompt!r:<30} {tok.decode(ids)!r}")
