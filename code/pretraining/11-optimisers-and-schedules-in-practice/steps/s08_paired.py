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


B = {"betas": (0.9, 0.95)}
a = [run({}, s) for s in range(1, 5)]
b = [run(B, s) for s in range(1, 5)]  # the same four seeds: the same weights at the start, the same batches
u = [run(B, s) for s in range(5, 9)]  # four other seeds
paired = [y - x for x, y in zip(a, b, strict=True)]
unpaired = [y - x for x, y in zip(a, u, strict=True)]
print("seed   0.999      0.95   paired   seed     0.95  unpaired")
for i in range(4):
    print(f"{i + 1:4d}{a[i]:8.4f}{b[i]:10.4f}{paired[i]:+9.4f}{i + 5:7d}{u[i]:9.4f}{unpaired[i]:+10.4f}")
for name, d in (("paired", paired), ("unpaired", unpaired)):
    sd = statistics.stdev(d)
    print(f"{name:<9} mean difference {statistics.mean(d):+.4f}, sd of a difference {sd:.4f}, "
          f"seeds per arm for two standard errors under 0.01: {math.ceil((2 * sd / 0.01) ** 2)}")
print(f"sd of one run: 0.999 {statistics.stdev(a):.4f}, 0.95 {statistics.stdev(b + u):.4f}")
