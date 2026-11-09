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


class HookStats:
    """Forward hooks on named modules. While on is true, each records the mean, the standard deviation and the
    largest absolute value of its module's output; pop() returns what was recorded and empties it."""

    def __init__(self, modules):
        self.on, self.stats = False, {}
        self.handles = [m.register_forward_hook(self.hook(name)) for name, m in modules.items()]

    def hook(self, name):
        def record(module, inputs, output):
            if self.on:
                x = output.detach()
                self.stats |= {f"{name}_mean": x.mean().item(), f"{name}_std": x.std().item(),
                               f"{name}_max": x.abs().max().item()}
        return record

    def pop(self):
        stats, self.stats = self.stats, {}
        return stats

    def remove(self):
        for h in self.handles:
            h.remove()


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
    hooks = HookStats({f"{kind}{i}": getattr(b, kind) if kind != "block" else b for i, b in enumerate(model.blocks)
                       for kind in ("attention", "feed_forward", "block")})
    log = RunLog(path)
    for step in range(r["steps"]):
        lr = lr_at(step, r)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = batch(corpus.train, G3.block_size, r["batch"], g)
        hooks.on = (step + 1) % 100 == 0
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
        metrics = {"loss": loss.item(), "lr": lr, "norm": norm, **norms, **ratios, **hooks.pop()}
        hooks.on = False  # the evaluation's forward passes are not the update's
        if (step + 1) % r["eval_every"] == 0:
            metrics["val"] = full_loss(model, real_val)
        log.log(step, **metrics)
    log.close()
    hooks.remove()
    return model


def ema(x, beta):
    """The exponential moving average of x, divided by 1 - beta^(t+1) so that its first values are not pulled to 0."""
    out, m = np.empty(len(x)), 0.0
    for t, v in enumerate(x):
        m = beta * m + (1 - beta) * v
        out[t] = m / (1 - beta ** (t + 1))
    return out


def band(logs, metric):
    """Across runs, at each update: the lowest, the median and the highest value of metric."""
    x = np.array([log[metric] for log in logs])
    return x.min(0), np.median(x, 0), x.max(0)


def spike(norm, start=200):
    """The largest norm after update start, divided by the median norm of the 100 updates before it."""
    return max(norm[t] / np.median(norm[t - 100:t]) for t in range(start, len(norm)))


SEEDS = (1, 2, 3, 4, 5)
logs = []
for seed in SEEDS:
    train(LOGS / f"s11_seed{seed}.jsonl", seed=seed)
    log = read_log(LOGS / f"s11_seed{seed}.jsonl")
    logs.append(log | {"smooth": ema(log["loss"], 0.99), "smooth_norm": ema(log["norm"], 0.9),
                       "ratio_per_lr": log["ratio_attn"] / log["lr"]})
print("update   smoothed loss        norm, EMA 0.9      attention ratio / lr   held-out")
for u in (100, 250, 500, 1000, 1500, 2000):
    cells = [band(logs, m) for m in ("smooth", "smooth_norm", "ratio_per_lr", "val")]
    print(f"{u:6d}" + "".join(f"{lo[u - 1]:9.3f} -{hi[u - 1]:6.3f}" for lo, _, hi in cells[:3])
          + (f"{cells[3][0][u - 1]:9.3f} -{cells[3][2][u - 1]:6.3f}" if u % 250 == 0 else ""))
print("largest norm after update 200 against the median of the 100 updates before it, by seed:",
      ", ".join(f"{spike(log['norm']):.2f}" for log in logs))
low, mid, high = band(logs, "smooth")
for name, x in (("smoothed loss, low", low), ("median", mid), ("high", high), ("raw loss, seed 1", logs[0]["loss"])):
    print(f"{name}, every 50 updates:", " ".join(f"{v:.3f}" for v in x[49::50]))
at = list(range(5, 101, 5)) + list(range(200, 2001, 100))  # dense through warmup, then every 100
print("at updates:", " ".join(str(u) for u in at))
for name, metric in (("norm, EMA 0.9", "smooth_norm"), ("attention ratio / lr", "ratio_per_lr")):
    low, mid, high = band(logs, metric)
    for label, x in (("low", low), ("median", mid), ("high", high)):
        print(f"{name}, {label}:", " ".join(f"{x[u - 1]:.3f}" for u in at))
