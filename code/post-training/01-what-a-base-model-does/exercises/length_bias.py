"""Exercise 8: how much of forced choice is a preference for shorter answers?"""
import random

import torch
from lab.base_model import BASE, base_model
from lab.gpt import GPT
from lab.tasks import FAMILIES, make_tasks

torch.set_num_threads(1)
base, tok = base_model("base")
torch.manual_seed(0)
untrained = GPT(BASE)
tasks = make_tasks(1200, seed=1)
rng = random.Random(3)
others = {f: [t.answer for t in tasks if t.family == f] for f in FAMILIES}
wrong = [rng.choice([a for a in others[t.family] if a != t.answer]) for t in tasks]


@torch.no_grad()
def log_prob(model, task, answer):
    p, a = tok.encode(f"Q: {task.prompt}\nA:"), tok.encode(" " + answer)
    logp = model(torch.tensor([p + a[:-1]]))[0].log_softmax(-1)
    return float(sum(logp[len(p) - 1 + i, t] for i, t in enumerate(a)))


n = lambda a: len(tok.encode(" " + a))  # noqa: E731
for name, model in [("untrained", untrained.eval()), ("base", base.eval())]:
    rows = [(log_prob(model, t, t.answer) > log_prob(model, t, w), n(t.answer), n(w))
            for t, w in zip(tasks, wrong, strict=True)]
    same = [win for win, a, b in rows if a == b]
    shorter = [win for win, a, b in rows if a < b]
    longer = [win for win, a, b in rows if a > b]
    print(f"{name:<10} equal length {sum(same) / len(same):.2f} ({len(same)})  "
          f"right shorter {sum(shorter) / len(shorter):.2f} ({len(shorter)})  "
          f"right longer {sum(longer) / len(longer):.2f} ({len(longer)})")
    echo = [win for (win, a, b), t in zip(rows, tasks, strict=True) if a == b and t.family == "echo"]
    print(f"{'':<10} echo, equal length {sum(echo) / len(echo):.2f} ({len(echo)})")
