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
        x, y = batch(corpus.train, G3.block_size, r["batch"], g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), r["clip"])
        opt.step()
        metrics = {"loss": loss.item(), "lr": lr}
        if (step + 1) % r["eval_every"] == 0:
            metrics["val"] = full_loss(model, real_val)
        log.log(step, **metrics)
    log.close()
    return model


path = LOGS / "s03.jsonl"
model = train(path)
loss = read_log(path)["loss"]
print(f"logged loss, updates 1801-2000: mean {loss[-200:].mean():.4f}, sd {loss[-200:].std():.4f}")
g = torch.Generator().manual_seed(7)  # fresh batches, scored by the final model, which no longer changes
with torch.no_grad():
    per_token = [F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="none").view(16, -1)
                 for x, y in (batch(corpus.train, G3.block_size, RECIPE["batch"], g) for _ in range(200))]
batch_loss = torch.stack([t.mean() for t in per_token])
window_loss = torch.cat([t.mean(1) for t in per_token])
tokens = torch.cat([t.flatten() for t in per_token])
print(f"final model, 200 fresh batches: mean {batch_loss.mean():.4f}, sd {batch_loss.std():.4f}")
print(f"sd predicted from windows, sd(window) / sqrt(16):  {window_loss.std() / 16 ** 0.5:.4f}")
print(f"sd predicted from tokens,  sd(token) / sqrt(1024): {tokens.std() / 1024 ** 0.5:.4f}")
