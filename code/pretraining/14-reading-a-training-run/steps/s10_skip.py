import json
import math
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
RECIPE = {"steps": 2000, "batch": 16, "lr": 8e-3, "warmup": 100, "wd": 0.1, "clip": 1.0, "eval_every": 250,
          "faults": (), "log_every": 1}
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


def train(path, seed=1, **arm):
    """G3 trained with the book's recipe, changed by arm, logging every update to path."""
    r = {**RECIPE, **arm}
    torch.manual_seed(seed)
    model = GPT(G3)
    opt = torch.optim.AdamW(param_groups(model, r["wd"]), lr=r["lr"])
    g = torch.Generator().manual_seed(seed)
    log = RunLog(path)
    skipped = 0
    for step in range(r["steps"]):
        lr = lr_at(step, r)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = batch(corpus.train, G3.block_size, r["batch"], g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        if step in r["faults"]:  # a planted fault: one gradient overflows, as in 16-bit arithmetic
            model.head.weight.grad[0, 0] = float("inf")
        norm = nn.utils.clip_grad_norm_(model.parameters(), r["clip"]).item()
        if math.isfinite(norm):
            opt.step()
        else:
            skipped += 1  # the guard: an update whose gradient is not finite is skipped
        metrics = {"loss": loss.item(), "lr": lr, "skipped": skipped}
        if (step + 1) % r["eval_every"] == 0:
            metrics["val"] = full_loss(model, real_val)
        if (step + 1) % r["log_every"] == 0:
            log.log(step, **metrics)
    log.close()
    return model


path = LOGS / "s10.jsonl"
faults = sorted(random.Random(3).sample(range(1000, 2000), 40))  # 40 faults in the second half
train(path, faults=faults, log_every=100)
log = read_log(path)
print(f"{len(log['step'])} lines logged; largest loss {np.nanmax(log['loss']):.3f}; "
      f"every logged loss finite: {bool(np.isfinite(log['loss']).all())}")
print(f"held-out loss at 2000: {log['val'][-1]:.4f}; skipped updates by the end: {int(log['skipped'][-1])}")
print("first faults:", faults[:5], "; skipped, as logged every 100:", [int(v) for v in log["skipped"][9:15]])
