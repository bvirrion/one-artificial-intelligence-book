import random
import statistics
import sys

import torch
import torch.nn.functional as F
from lab.base_model import full_loss
from lab.corpus import batch, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.schedules import warmup_cosine
from torch import nn

sys.stdout.reconfigure(line_buffering=True)
corpus = load_corpus("base")
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)  # so that the held-out tokens come from every domain
real_val = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])[:65536]
G3 = GPTConfig(corpus.tok.vocab_size, d=64, heads=4, layers=2, block_size=64)
STEPS, BATCH = 2000, 16
G3_RECIPE = {"lr": 2e-3, "warmup": 100, "total": STEPS, "schedule": warmup_cosine,
             "betas": (0.9, 0.999), "eps": 1e-8, "wd": 0.1}


def run(arm, seed):
    """G3 trained with its recipe, changed by arm; seed draws the weights and the data order. Held-out loss."""
    r = {**G3_RECIPE, **arm}
    torch.manual_seed(seed)
    model = GPT(G3)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(param_groups(model, r["wd"]), lr=r["lr"], betas=r["betas"], eps=r["eps"])
    for step in range(STEPS):
        for group in opt.param_groups:
            group["lr"] = r["schedule"](step, r["total"], r["warmup"], r["lr"])
        x, y = batch(corpus.train, G3.block_size, BATCH, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return full_loss(model, real_val)


SEEDS = range(1, 6)
a = [run({}, s) for s in SEEDS]
b = [run({"betas": (0.9, 0.95)}, s) for s in SEEDS]
print("seed   beta2 0.999   beta2 0.95   difference")
for s, la, lb in zip(SEEDS, a, b, strict=True):
    print(f"{s:4d}{la:14.4f}{lb:13.4f}{lb - la:+13.4f}")
sd = statistics.stdev(a)
print(f"seed 1 alone: 0.95 {'wins' if b[0] < a[0] else 'loses'} by {abs(b[0] - a[0]):.4f}")
print(f"five seeds: mean difference {statistics.mean(b) - statistics.mean(a):+.4f}")
print(f"standard deviation of one run, beta2 0.999: {sd:.4f}")
for n in (1, 3, 5, 10, 20):
    print(f"{n:2d} seeds per arm: two standard errors of a difference = {2 * sd * (2 / n) ** 0.5:.4f}")
