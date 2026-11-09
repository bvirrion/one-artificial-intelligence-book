import random
import sys

import torch
import torch.nn.functional as F
from lab.base_model import full_loss
from lab.corpus import batch, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.run import compare_runs, param_groups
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


def floor_tenth(step, total, warmup, lr):
    """The lab's cosine with a floor at a tenth of the peak, as most published runs set it."""
    return warmup_cosine(step, total, warmup, lr, min_lr=lr / 10)


BOOK = {**RECIPE, "schedule": floor_tenth}  # the chapter's recipe: what each line rests on, in the text
for key in ("lr", "warmup", "total", "betas", "eps", "wd"):
    print(f"{key:<8} G3 {G3_RECIPE[key]!s:<12} book {BOOK[key]!s:<12}")
print(f"schedule G3 {G3_RECIPE['schedule'].__name__:<12} book {BOOK['schedule'].__name__}")
r = compare_runs(run, G3_RECIPE, BOOK, [1, 2, 3])
print("G3's recipe:  " + ", ".join(f"{v:.4f}" for v in r["a"]))
print("the book's:   " + ", ".join(f"{v:.4f}" for v in r["b"]))
print(f"difference {r['diff']:+.4f}, 95 % interval [{r['low']:+.4f}, {r['high']:+.4f}]: {r['verdict']}")
