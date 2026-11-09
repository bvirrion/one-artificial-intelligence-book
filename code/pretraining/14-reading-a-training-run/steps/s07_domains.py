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
DOMAIN_VAL = {}  # each domain's held-out text: the first 16,384 tokens of its validation documents
for s in (s for s in corpus.domains if s.split == "val"):
    DOMAIN_VAL[s.domain] = torch.cat([DOMAIN_VAL.get(s.domain, torch.tensor([], dtype=torch.long)),
                                      corpus.val[s.start:s.end]])[:16384]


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
            metrics |= {f"val_{d}": full_loss(model, ids) for d, ids in DOMAIN_VAL.items()}
        log.log(step, **metrics)
    log.close()
    return model


path = LOGS / "s07.jsonl"
train(path)
log = read_log(path)
evals = np.flatnonzero(~np.isnan(log["val"]))
print("domain     " + "".join(f"{int(log['step'][i]) + 1:>8}" for i in evals) + "    fall  after 1000")
for name, key in [*((d, f"val_{d}") for d in DOMAIN_VAL), ("all", "val")]:
    v = log[key][evals]
    fall, late = v[0] - v[-1], (v[3] - v[-1]) / (v[0] - v[-1])  # the fall, and the share of it after update 1000
    print(f"{name:<11}" + "".join(f"{x:8.3f}" for x in v) + f"{fall:8.3f}{late:12.2f}")
