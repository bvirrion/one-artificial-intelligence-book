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
             "betas": (0.9, 0.999), "eps": 1e-8, "wd": 0.1}


def run(arm, seed):
    """G3 trained with its recipe, changed by arm; seed draws the weights and the data order. Held-out loss.
    An arm with a list under "trace" gets the training loss of every step appended to it."""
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
        if "trace" in r:
            r["trace"].append(loss.item())
    return full_loss(model, real_val)


print("peak   warmup   training loss at steps 1, 10, 50, 200, highest   held-out")
for lr in (8e-3, 3.2e-2):  # the best peak of s03, and the first that failed on both seeds
    for warmup in (0, 100, 400):
        trace = []
        loss = run({"lr": lr, "warmup": warmup, "trace": trace}, 1)
        print(f"{lr:7.1e}{warmup:5d}   " + ", ".join(f"{trace[i]:5.2f}" for i in (0, 9, 49, 199))
              + f", {max(trace):5.2f}        {loss:.4f}")
