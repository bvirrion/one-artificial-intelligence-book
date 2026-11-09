import math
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
RECIPE = {**G3_RECIPE, "lr": 8e-3}  # the best peak of the sweep, four times G3's


def run(arm, seed):
    """G3 trained with RECIPE, changed by arm; seed draws the weights and the data order. Held-out loss."""
    r = {**RECIPE, **arm}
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


def cosine_by_hand(step, total, warmup, lr):
    """A cosine written out without the lab's clamp at the end: past total it turns back up."""
    if step < warmup:
        return lr * (step + 1) / warmup
    return 0.5 * lr * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))


def floor_tenth(step, total, warmup, lr):
    """The lab's cosine with a floor at a tenth of the peak, as most published runs set it."""
    return warmup_cosine(step, total, warmup, lr, min_lr=lr / 10)


ARMS = {"cosine over 2,000": {}, "cosine over 2,400": {"total": 2400}, "cosine over 8,000": {"total": 8000},
        "floor of a tenth": {"schedule": floor_tenth},
        "by hand over 1,000": {"total": 1000, "schedule": cosine_by_hand}}
print(f"{'schedule':<20}{'last lr':>9}{'seed 1':>9}{'seed 2':>9}{'mean':>9}")
for name, arm in ARMS.items():
    r = {**RECIPE, **arm}
    last = r["schedule"](STEPS - 1, r["total"], r["warmup"], r["lr"])
    losses = [run(arm, s) for s in (1, 2)]
    print(f"{name:<20}{last:9.1e}" + "".join(f"{v:9.4f}" for v in losses) + f"{statistics.mean(losses):9.4f}")
