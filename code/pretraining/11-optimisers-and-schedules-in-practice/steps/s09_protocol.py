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
held_tokens = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])
real_val, fresh_val = held_tokens[:65536], held_tokens[65536:131072]  # two held-out sets, no paragraph in both
G3 = GPTConfig(corpus.tok.vocab_size, d=64, heads=4, layers=2, block_size=64)
STEPS, BATCH = 2000, 16
G3_RECIPE = {"lr": 2e-3, "warmup": 100, "total": STEPS, "schedule": warmup_cosine,
             "betas": (0.9, 0.999), "eps": 1e-8, "wd": 0.1}
RECIPE = {**G3_RECIPE, "lr": 8e-3}  # the best peak of the sweep, four times G3's


def run(arm, seed):
    """G3 trained with RECIPE, changed by arm; seed draws the weights and the data order. The loss on
    the held-out set the arm names, real_val if it names none."""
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
    return full_loss(model, r.get("held_out", real_val))


T95 = (12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23)  # Student's t, two-sided 95 %, 1 to 10 df


def compare(run_fn, a, b, seeds):
    """A paired comparison: both arms on the same seeds; the mean of the differences b - a, its 95 % interval,
    and a verdict: "b better", "a better", or "undetectable" when the interval holds 0."""
    d = [run_fn(b, s) - run_fn(a, s) for s in seeds]
    mean, se = statistics.mean(d), statistics.stdev(d) / len(d) ** 0.5
    half = T95[min(len(d) - 1, 10) - 1] * se
    verdict = "b better" if mean + half < 0 else "a better" if mean - half > 0 else "undetectable"
    return mean, mean - half, mean + half, verdict


CANDIDATES = {"warmup 50": {"warmup": 50}, "warmup 200": {"warmup": 200}, "eps 1e-6": {"eps": 1e-6},
              "beta1 0.85": {"betas": (0.85, 0.999)}}  # four small changes to the recipe
tuned = {name: run(arm, 1) for name, arm in {"recipe": {}, **CANDIDATES}.items()}  # seed 1, scored on real_val
best = min(CANDIDATES, key=tuned.get)
print("tuning on seed 1 and real_val: " + ", ".join(f"{k} {v:.4f}" for k, v in tuned.items()))
print(f"chosen: {best}, ahead of the recipe by {tuned['recipe'] - tuned[best]:.4f} on the runs it was chosen on")
fresh = {**CANDIDATES[best], "held_out": fresh_val}
mean, low, high, verdict = compare(run, {"held_out": fresh_val}, fresh, range(2, 5))
print(f"fresh seeds 2-4 on fresh_val: difference {mean:+.4f}, 95 % interval [{low:+.4f}, {high:+.4f}]: {verdict}")
