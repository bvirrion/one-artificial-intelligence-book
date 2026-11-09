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
G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
RECIPE = {"steps": 1000, "micro": 2, "accum": 8, "optimiser": "adamw", "lr": 8e-3, "warmup": 50, "clip": 1.0,
          "divide": True}


def train(arm, seed=1):
    """G2 trained with RECIPE changed by arm: each update sums `accum` micro-batches of `micro` windows. Returns the
    held-out loss and, per update, the training loss and the global gradient norm before the clip and after it."""
    r = {**RECIPE, **arm}
    torch.manual_seed(seed)
    model = GPT(G2)
    g = torch.Generator().manual_seed(seed)
    if r["optimiser"] == "sgd":
        opt = torch.optim.SGD(param_groups(model, 0.0), lr=r["lr"], momentum=0.9)
    else:
        opt = torch.optim.AdamW(param_groups(model, 0.1), lr=r["lr"], betas=(0.9, 0.999))
    log = {"loss": [], "before": [], "after": []}
    for step in range(r["steps"]):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, r["steps"], r["warmup"], r["lr"])
        opt.zero_grad()
        total = 0.0
        for _ in range(r["accum"]):
            x, y = batch(corpus.train, G2.block_size, r["micro"], g)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            (loss / r["accum"] if r["divide"] else loss).backward()
            total += loss.item() / r["accum"]
        log["loss"].append(total)
        log["before"].append(nn.utils.clip_grad_norm_(model.parameters(), r["clip"]).item())
        log["after"].append(torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item())
        opt.step()
    return full_loss(model, real_val), log


def clip_fraction(log, threshold, first=0, last=None):
    """The share of updates whose global norm, before the clip, was above the threshold."""
    norms = log["before"][first:last]
    return sum(n > threshold for n in norms) / len(norms)


print("clip at   held-out, seeds 1-3      mean     clipped: all steps, 1-100, 101-500, 501-1000")
for clip in (0.25, 0.5, 1.0, 2.0, float("inf")):  # one micro-batch of 16: the same update, twice as fast
    runs = [train({"clip": clip, "micro": 16, "accum": 1}, seed) for seed in (1, 2, 3)]
    losses = [loss for loss, _ in runs]
    parts = [sum(clip_fraction(log, clip, a, b) for _, log in runs) / 3
             for a, b in ((0, None), (0, 100), (100, 500), (500, 1000))]
    print(f"{clip:7.2f}  " + "".join(f"{x:8.4f}" for x in losses) + f"{sum(losses) / 3:9.4f}     "
          + ", ".join(f"{p:.2f}" for p in parts))
log = runs[0][1]  # seed 1, no clip
medians = [sorted(log["before"][a:a + 50])[25] for a in range(0, 1000, 50)]
print("unclipped norm, median of each 50 updates: " + " ".join(f"{m:.2f}" for m in medians))
