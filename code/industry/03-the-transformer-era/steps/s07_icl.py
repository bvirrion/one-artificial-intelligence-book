"""In-context learning measured on our own small base model (Book 5): the mean log-probability
of the right answer, and the share of its tokens ranked first, after k worked examples."""
import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.tasks import make_tasks

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()
tasks, examples = make_tasks(200, seed=1), make_tasks(600, seed=2)


def prompt(task, k):
    shots = [e for e in examples if e.family == task.family][:k]
    return "".join(f"Q: {e.prompt}\nA: {e.answer}\n" for e in shots) + f"Q: {task.prompt}\nA:"


@torch.no_grad()
def score(task, k):
    head = tok.encode(prompt(task, k))
    ids = torch.tensor([tok.encode(prompt(task, k) + " " + task.answer)])
    assert ids.shape[1] <= model.cfg.block_size
    n = ids.shape[1] - len(head)
    logp = F.log_softmax(model(ids)[0, :-1], dim=-1)[-n:]
    target = ids[0, 1:][-n:]
    top1 = (logp.argmax(1) == target).float().mean().item()
    return logp.gather(1, target[:, None]).mean().item(), top1


print(" k  prompt tokens  log-prob of answer  answer tokens top-1")
for k in (0, 1, 2, 3):  # four would overflow the model's 128-token window
    s = [score(t, k) for t in tasks]
    length = sum(len(tok.encode(prompt(t, k))) for t in tasks) / len(tasks)
    logp, top1 = (sum(x) / len(s) for x in zip(*s, strict=True))
    print(f"{k:2}  {length:13.1f}  {logp:18.3f}  {top1:19.1%}")
