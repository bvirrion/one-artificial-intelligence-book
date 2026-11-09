import random

import torch
from lab.base_model import BASE, base_model, full_loss
from lab.corpus import load_documents
from lab.gpt import GPT
from lab.sft import chat_prompt, score_tasks
from lab.tasks import FAMILIES, make_tasks

torch.set_num_threads(1)
base, tok = base_model("base")
small, _ = base_model("small")
torch.manual_seed(0)
untrained = GPT(BASE)
tasks = make_tasks(1200, seed=1)
text = "".join(doc for _, _, doc in load_documents("base", split="val"))[:120_000]
val = torch.tensor(tok.encode(text))


def prompt(task):
    return tok.encode(f"Q: {task.prompt}\nA:")


@torch.no_grad()
def log_prob(model, task, answer):
    p, a = prompt(task), tok.encode(" " + answer)
    logp = model(torch.tensor([p + a[:-1]]))[0].log_softmax(-1)
    return float(sum(logp[len(p) - 1 + i, t] for i, t in enumerate(a)))


rng = random.Random(3)
others = {f: [t.answer for t in tasks if t.family == f] for f in FAMILIES}
wrong = [rng.choice([a for a in others[t.family] if a != t.answer]) for t in tasks]

print(f"{len(val)} tokens of held-out text")
print(f"{'model':<10} {'parameters':>10} {'val loss':>8} {'task score':>10} "
      f"{'forced choice':>13} {'echo':>5}")
for name, model in [("untrained", untrained), ("small", small), ("base", base)]:
    model.eval()
    loss = full_loss(model, val, block_size=64)
    score = score_tasks(model, tok, tasks[:300], prompt=chat_prompt).score
    wins = [log_prob(model, t, t.answer) > log_prob(model, t, w) for t,
            w in zip(tasks, wrong, strict=True)]
    echo = [win for win, t in zip(wins, tasks, strict=True) if t.family == "echo"]
    n = sum(p.numel() for p in model.parameters())
    choice, echo = sum(wins) / len(wins), sum(echo) / len(echo)
    print(f"{name:<10} {n:>10,} {loss:>8.3f} {score:>10.2f} {choice:>13.2f} {echo:>5.2f}")
