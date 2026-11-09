import random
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
             "betas": (0.9, 0.999), "eps": 1e-8, "wd": 0.1,
             "optimiser": lambda groups, r: torch.optim.AdamW(groups, lr=r["lr"], betas=r["betas"], eps=r["eps"])}
RECIPE = {**G3_RECIPE, "lr": 8e-3}  # the best peak of the sweep, four times G3's


def run(arm, seed):
    """G3 trained with RECIPE, changed by arm; seed draws the weights and the data order. Held-out loss."""
    r = {**RECIPE, **arm}
    torch.manual_seed(seed)
    model = GPT(G3)
    g = torch.Generator().manual_seed(seed)
    opt = r["optimiser"](param_groups(model, r["wd"]), r)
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


RIVALS = {  # each with no decay but AdamW's own: chapter 10 found that decay buys nothing at this budget
    "SGD, momentum 0.9": ({"wd": 0.0, "optimiser": lambda g, r: torch.optim.SGD(g, lr=r["lr"], momentum=0.9)},
                          (0.1, 0.3, 1.0)),
    "Adam": ({"wd": 0.0, "optimiser": lambda g, r: torch.optim.Adam(g, lr=r["lr"], betas=r["betas"], eps=r["eps"])},
             (4e-3, 8e-3, 1.6e-2)),
    "AdamW, decay 0.1": ({}, (4e-3, 8e-3, 1.6e-2)),
}
print(f"{'optimiser':<20}{'peak lr':>8}{'held-out':>10}")
for name, (arm, lrs) in RIVALS.items():
    for lr in lrs:
        print(f"{name:<20}{lr:8.1e}{run({**arm, 'lr': lr}, 1):10.4f}")
