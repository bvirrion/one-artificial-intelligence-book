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


def range_test(lo=1e-5, hi=1.0, steps=300, seed=1):
    """Book 3's LR range test on G3: the rate grows geometrically from lo to hi, one batch a step, no schedule.
    The loss smoothed with weight 0.2 on the newest value; the rate of the steepest fall and of the lowest point."""
    torch.manual_seed(seed)
    model, g, smooth, rows = GPT(G3), torch.Generator().manual_seed(seed), None, []
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=lo, betas=(0.9, 0.999))
    for step in range(steps):
        lr = lo * (hi / lo) ** (step / (steps - 1))
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = batch(corpus.train, G3.block_size, BATCH, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        smooth = loss.item() if smooth is None else 0.8 * smooth + 0.2 * loss.item()
        rows.append((lr, smooth))
    lowest = min(range(steps), key=lambda i: rows[i][1])
    fall = min(range(1, lowest + 1), key=lambda i: rows[i][1] - rows[i - 1][1])  # before the lowest point
    return rows[fall][0], rows[lowest][0]


steepest, lowest = range_test()
print(f"range test: steepest fall at {steepest:.1e}, lowest point at {lowest:.1e}, a tenth of it {lowest / 10:.1e}")
print("peak lr    seed 1    seed 2      mean")
for lr in (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2):
    losses = [run({"lr": lr}, s) for s in (1, 2)]
    print(f"{lr:7.1e}" + "".join(f"{v:10.4f}" for v in losses) + f"{statistics.mean(losses):10.4f}")
