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


ADAM = {"clip": float("inf")}  # AdamW, as in the recipe, with no clip
print("AdamW, no clip      held-out   mean norm   training loss at step 1,000")
for divide in (True, False):
    loss, log = train({**ADAM, "divide": divide})
    print(f"{'divided by 8' if divide else 'not divided':<20}{loss:8.4f}{sum(log['before']) / 1000:12.3f}"
          f"{log['loss'][-1]:14.4f}")
