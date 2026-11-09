import random
import statistics

import torch
from lab.base_model import base_model
from lab.tasks import FAMILIES, make_tasks

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()
tasks = make_tasks(1200, seed=1)


def prompt(task):
    return tok.encode(f"Q: {task.prompt}\nA:")


@torch.no_grad()
def rank(task, answer):
    """Where the answer's first token comes among all 528, after the prompt: 1 is the model's
    favourite."""
    logits = model(torch.tensor([prompt(task)]))[0, -1]
    first = tok.encode(" " + answer)[0]
    return int((logits > logits[first]).sum()) + 1


@torch.no_grad()
def log_prob(task, answer):
    """The log-probability of the whole answer, token by token, after the prompt."""
    p, a = prompt(task), tok.encode(" " + answer)
    logp = model(torch.tensor([p + a[:-1]]))[0].log_softmax(-1)
    return float(sum(logp[len(p) - 1 + i, t] for i, t in enumerate(a)))


rng = random.Random(3)
others = {f: [t.answer for t in tasks if t.family == f] for f in FAMILIES}
wrong = [rng.choice([a for a in others[t.family] if a != t.answer]) for t in tasks]

print(f"{'family':<13} {'rank right':>10} {'rank wrong':>10}   forced choice")
for family in FAMILIES:
    pairs = [(t, w) for t, w in zip(tasks, wrong, strict=True) if t.family == family]
    right_rank = statistics.median(rank(t, t.answer) for t, _ in pairs)
    wrong_rank = statistics.median(rank(t, w) for t, w in pairs)
    choice = sum(log_prob(t, t.answer) > log_prob(t, w) for t, w in pairs) / len(pairs)
    print(f"{family:<13} {right_rank:>10.1f} {wrong_rank:>10.1f}   {choice:.2f}")
