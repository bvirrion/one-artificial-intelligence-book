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


ARMS = {"beta2 0.9": {"betas": (0.9, 0.9)}, "beta2 0.95": {"betas": (0.9, 0.95)},
        "beta2 0.99": {"betas": (0.9, 0.99)}, "beta2 0.999": {}}
results = {name: [run(arm, s) for s in (1, 2)] for name, arm in ARMS.items()}
base = statistics.mean(results["beta2 0.999"])
print(f"{'arm':<13}{'seed 1':>9}{'seed 2':>9}{'mean':>9}{'vs 0.999':>10}")
for name, losses in results.items():
    mean = statistics.mean(losses)
    print(f"{name:<13}" + "".join(f"{v:9.4f}" for v in losses) + f"{mean:9.4f}{mean - base:+10.4f}")
sd = statistics.mean(statistics.variance(v) for v in results.values()) ** 0.5
print(f"pooled sd of one run {sd:.4f}; two standard errors of a difference of 2-seed means {2 * sd:.4f}")
