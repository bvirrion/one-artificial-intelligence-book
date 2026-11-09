import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab.base_model import full_loss
from lab.corpus import load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runcache import cache_dir
from lab.schedules import warmup_cosine
from lab.trainer import windows
from torch import nn

sys.stdout.reconfigure(line_buffering=True)
corpus = load_corpus("base")
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)  # so that the held-out tokens come from every domain
real_val = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])[:65536]
G3 = GPTConfig(corpus.tok.vocab_size, d=64, heads=4, layers=2, block_size=64)
RECIPE = {"steps": 2000, "batch": 16, "lr": 8e-3, "warmup": 100, "wd": 0.1, "clip": 1.0, "eval_every": 250}
LOGS = cache_dir() / "pretraining-14"
SPANS = sorted((s.start, s.domain) for s in corpus.domains if s.split == "train")
DOMAINS = list(dict.fromkeys(d for _, d in SPANS))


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


def train(path, seed=1, **arm):
    """G3 trained with the book's recipe, changed by arm, logging every update to path."""
    r = {**RECIPE, **arm}
    torch.manual_seed(seed)
    model = GPT(G3)
    opt = torch.optim.AdamW(param_groups(model, r["wd"]), lr=r["lr"])
    g = torch.Generator().manual_seed(seed)
    log = RunLog(path)
    for step in range(r["steps"]):
        lr = lr_at(step, r)
        for group in opt.param_groups:
            group["lr"] = lr
        starts = torch.randint(len(corpus.train) - G3.block_size - 1, (r["batch"],), generator=g)  # as batch() draws
        x, y = windows(corpus.train, starts, G3.block_size)
        where = np.searchsorted([s for s, _ in SPANS], starts.numpy(), side="right") - 1
        mix = {f"mix_{d}": float(np.mean([SPANS[i][1] == d for i in where])) for d in DOMAINS}
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), r["clip"])
        opt.step()
        metrics = {"loss": loss.item(), "lr": lr, **mix}
        if (step + 1) % r["eval_every"] == 0:
            metrics["val"] = full_loss(model, real_val)
        log.log(step, **metrics)
    log.close()
    return model


path = LOGS / "s08.jsonl"
train(path)
log = read_log(path)
last = slice(1000, 2000)
loss = log["loss"][last]
t = np.linspace(-1, 1, len(loss))
trend = np.column_stack([np.ones_like(t), t, t**2])
mix = np.column_stack([log[f"mix_{d}"][last] for d in DOMAINS[1:]])  # the first domain is the reference


def r2(X):
    coef = np.linalg.lstsq(X, loss, rcond=None)[0]
    return 1 - np.var(loss - X @ coef) / np.var(loss), coef


r_trend, _ = r2(trend)
r_both, coef = r2(np.column_stack([trend, mix]))
print(f"updates 1001-2000: loss sd {loss.std():.4f}; variance explained by the trend {r_trend:.3f}, "
      f"by trend and batch mix {r_both:.3f}")
print(f"a batch all of one domain, against all {DOMAINS[0]}: "
      + ", ".join(f"{d} {c:+.2f}" for d, c in zip(DOMAINS[1:], coef[3:], strict=True)))
print("windows per batch from each domain, mean: "
      + ", ".join(f"{d} {16 * log[f'mix_{d}'].mean():.1f}" for d in DOMAINS))
