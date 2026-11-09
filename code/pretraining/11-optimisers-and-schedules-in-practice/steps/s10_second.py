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
G3_RECIPE = {"cfg": G3, "lr": 2e-3, "warmup": 100, "steps": STEPS, "total": STEPS, "schedule": warmup_cosine,
             "betas": (0.9, 0.999), "eps": 1e-8, "wd": 0.1}
RECIPE = {**G3_RECIPE, "lr": 8e-3}  # the best peak of the sweep, four times G3's


def run(arm, seed):
    """G3 trained with RECIPE, changed by arm; seed draws the weights and the data order. Held-out loss."""
    r = {**RECIPE, **arm}
    torch.manual_seed(seed)
    model = GPT(r["cfg"])
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(param_groups(model, r["wd"]), lr=r["lr"], betas=r["betas"], eps=r["eps"])
    for step in range(r["steps"]):
        for group in opt.param_groups:
            group["lr"] = r["schedule"](step, r["total"], r["warmup"], r["lr"])
        x, y = batch(corpus.train, r["cfg"].block_size, BATCH, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return full_loss(model, real_val)


G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
SECOND = {"half the budget": {"steps": STEPS // 2, "total": STEPS // 2}, "a smaller model, G2": {"cfg": G2}}
for name, where in SECOND.items():
    r = compare_runs(run, where, {**where, "betas": (0.9, 0.95)}, [1, 2, 3])
    print(f"{name}: beta2 0.999 " + ", ".join(f"{v:.4f}" for v in r["a"]) + "; 0.95 "
          + ", ".join(f"{v:.4f}" for v in r["b"]))
    print(f"   difference {r['diff']:+.4f}, 95 % interval [{r['low']:+.4f}, {r['high']:+.4f}]: {r['verdict']}")
