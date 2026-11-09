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
RECIPE = {"steps": 2000, "batch": 16, "lr": 8e-3, "warmup": 100, "wd": 0.1, "clip": 1.0, "eval_every": 250,
          "spikes": {}}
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
        lr = lr_at(step, r) * r["spikes"].get(step, 1)  # spikes: {update: factor on its rate}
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




def ema(x, beta):
    """The exponential moving average of x, divided by 1 - beta^(t+1) so that its first values are not pulled to 0."""
    out, m = np.empty(len(x)), 0.0
    for t, v in enumerate(x):
        m = beta * m + (1 - beta) * v
        out[t] = m / (1 - beta ** (t + 1))
    return out


def window_mean(x, n):
    """The mean of the last n values, or of all values so far at the start."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    return np.array([(c[t + 1] - c[max(0, t + 1 - n)]) / min(t + 1, n) for t in range(len(x))])


SPIKE = 1200
for name, arm in (("clean", {}), ("spiked", {"spikes": {SPIKE: 40.0}})):
    train(LOGS / f"s04_{name}.jsonl", **arm)
clean, spiked = (read_log(LOGS / f"s04_{n}.jsonl") for n in ("clean", "spiked"))
print(f"one update at {SPIKE} with 40 times its rate; held-out at 2000: clean {clean['val'][-1]:.4f}, "
      f"spiked {spiked['val'][-1]:.4f}")
print("view               largest excursion over clean   at update   updates above clean + 0.1")
for name, f in (("raw", lambda x: x), ("EMA 0.9", lambda x: ema(x, 0.9)), ("EMA 0.99", lambda x: ema(x, 0.99)),
                ("EMA 0.999", lambda x: ema(x, 0.999)), ("mean of 100", lambda x: window_mean(x, 100))):
    gap = f(spiked["loss"]) - f(clean["loss"])
    print(f"{name:<18}{gap.max():22.3f}{int(gap.argmax()) + 1:17d}{int((gap > 0.1).sum()):19d}")
for name, f in (("raw", lambda x: x), ("EMA 0.99", lambda x: ema(x, 0.99)), ("EMA 0.999", lambda x: ema(x, 0.999))):
    gap = f(spiked["loss"]) - f(clean["loss"])
    print(f"{name} over clean, every 10 updates from 1192:", " ".join(f"{v:.2f}" for v in gap[1191:1491:10]))
