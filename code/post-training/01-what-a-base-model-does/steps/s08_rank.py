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


print(f"chance: median rank {(1 + model.cfg.vocab_size) / 2}")
for family in FAMILIES:
    ranks = [rank(t, t.answer) for t in tasks if t.family == family]
    top = sum(r == 1 for r in ranks) / len(ranks)
    print(f"{family:<13} median rank {statistics.median(ranks):>5.1f}   ranked first {top:.2f}")
