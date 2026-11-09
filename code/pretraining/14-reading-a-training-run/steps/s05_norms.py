import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab.base_model import full_loss
from lab.corpus import batch, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runcache import cache_dir
from lab.schedules import warmup_cosine
from torch import nn

sys.stdout.reconfigure(line_buffering=True)
corpus = load_corpus("base")
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)  # so that the held-out tokens come from every domain
real_val = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])[:65536]
G3 = GPTConfig(corpus.tok.vocab_size, d=64, heads=4, layers=2, block_size=64)
RECIPE = {"steps": 2000, "batch": 16, "lr": 8e-3, "warmup": 100, "wd": 0.1, "clip": 1.0, "eval_every": 250}
LOGS = cache_dir() / "pretraining-14"


class RunLog:
    """A run's log: one line of JSON per call, the step and its metrics as plain numbers."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", encoding="utf8")

    def log(self, step, **metrics):
        self.file.write(json.dumps({"step": step, **metrics}) + "\n")

    def close(self):
        self.file.close()


def read_log(path):
    """The log as one array per metric, NaN on the lines that lack it."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]
    keys = dict.fromkeys(k for row in rows for k in row)
    return {k: np.array([row.get(k, np.nan) for row in rows], dtype=float) for k in keys}


def lr_at(step, r):
    """The book's schedule (chapter 11): warmup, then a cosine down to a tenth of the peak."""
    return warmup_cosine(step, r["steps"], r["warmup"], r["lr"], min_lr=r["lr"] / 10)


def parts(model):
    """The model's parameters in five parts, by name: embeddings, attention, feed-forward, norms and head."""
    out = {"embed": [], "attn": [], "ffn": [], "norm": [], "head": []}
    for name, p in model.named_parameters():
        part = ("embed" if name.startswith(("token", "position")) else "attn" if ".attention." in name
                else "ffn" if ".feed_forward." in name else "head" if name.startswith("head") else "norm")
        out[part].append(p)
    return out


def train(path, seed=1, **arm):
    """G3 trained with the book's recipe, changed by arm, logging every update to path."""
    r = {**RECIPE, **arm}
    torch.manual_seed(seed)
    model = GPT(G3)
    opt = torch.optim.AdamW(param_groups(model, r["wd"]), lr=r["lr"])
    g = torch.Generator().manual_seed(seed)
    groups = parts(model)
    log = RunLog(path)
    for step in range(r["steps"]):
        lr = lr_at(step, r)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = batch(corpus.train, G3.block_size, r["batch"], g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        norms = {f"grad_{k}": torch.cat([p.grad.flatten() for p in ps]).norm().item() for k, ps in groups.items()}
        norm = nn.utils.clip_grad_norm_(model.parameters(), r["clip"]).item()  # the norm before the clip
        before = {k: [p.detach().clone() for p in ps] for k, ps in groups.items()}
        opt.step()
        ratios = {f"ratio_{k}": (torch.cat([(p - b).flatten() for p, b in zip(ps, before[k], strict=True)]).norm()
                                 / torch.cat([b.flatten() for b in before[k]]).norm()).item()
                  for k, ps in groups.items()}
        metrics = {"loss": loss.item(), "lr": lr, "norm": norm, **norms, **ratios}
        if (step + 1) % r["eval_every"] == 0:
            metrics["val"] = full_loss(model, real_val)
        log.log(step, **metrics)
    log.close()
    return model


path = LOGS / "s05.jsonl"
train(path)
log = read_log(path)
PHASES = {"warmup 1-100": slice(0, 100), "101-500": slice(100, 500), "501-1500": slice(500, 1500),
          "1501-2000": slice(1500, 2000)}
print("updates        norm before clip   clipped" + "".join(f"{'ratio ' + k:>13}" for k in parts(GPT(G3))))
for name, s in PHASES.items():
    ratios = "".join(f"{np.median(log[f'ratio_{k}'][s]):13.1e}" for k in parts(GPT(G3)))
    print(f"{name:<15}{np.median(log['norm'][s]):12.3f}{(log['norm'][s] > 1.0).mean():12.2f}{ratios}")
print("largest norm before clip:", f"{log['norm'].max():.2f} at update {int(log['norm'].argmax()) + 1};",
      "share of the squared norm in each part, median:",
      ", ".join(f"{k} {np.median(log[f'grad_{k}'] ** 2 / log['norm'] ** 2):.2f}" for k in parts(GPT(G3))))
