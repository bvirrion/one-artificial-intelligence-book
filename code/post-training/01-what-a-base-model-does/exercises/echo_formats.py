"""Exercise 7: does another format make the base model copy? Forced choice on echo tasks, three formats."""
import random

import torch
from lab.base_model import base_model
from lab.tasks import make_tasks

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()
tasks = [t for t in make_tasks(1800, seed=1) if t.family == "echo"]
rng = random.Random(3)
wrong = [rng.choice([u.answer for u in tasks if u.answer != t.answer]) for t in tasks]
FORMATS = {
    "Q: Repeat: w\\nA:": lambda w: f"Q: Repeat: {w}\nA:",
    "w w w": lambda w: f"{w} {w} {w}",
    "the word w, the word": lambda w: f"the word {w}, the word",
}


@torch.no_grad()
def log_prob(prefix, answer):
    p, a = tok.encode(prefix), tok.encode(" " + answer)
    logp = model(torch.tensor([p + a[:-1]]))[0].log_softmax(-1)
    return float(sum(logp[len(p) - 1 + i, t] for i, t in enumerate(a)))


for name, fmt in FORMATS.items():
    wins = [log_prob(fmt(t.answer), t.answer) > log_prob(fmt(t.answer), w) for t, w in zip(tasks, wrong, strict=True)]
    print(f"{name:<18} forced choice {sum(wins) / len(wins):.2f} over {len(wins)} tasks")
