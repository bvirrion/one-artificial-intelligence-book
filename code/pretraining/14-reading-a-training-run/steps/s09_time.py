import json
import random
import sys
import time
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
        start = time.perf_counter()
        x, y = batch(corpus.train, G3.block_size, r["batch"], g)
        data = time.perf_counter() - start
        hooks.on = (step + 1) % 100 == 0
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        clock = time.perf_counter()
        norms = {f"grad_{k}": torch.cat([p.grad.flatten() for p in ps]).norm().item() for k, ps in groups.items()}
        logging = time.perf_counter() - clock
        norm = nn.utils.clip_grad_norm_(model.parameters(), r["clip"]).item()  # the norm before the clip
        clock = time.perf_counter()
        before = {k: [p.detach().clone() for p in ps] for k, ps in groups.items()}
        logging += time.perf_counter() - clock
        opt.step()
        clock = time.perf_counter()
        ratios = {f"ratio_{k}": (torch.cat([(p - b).flatten() for p, b in zip(ps, before[k], strict=True)]).norm()
                                 / torch.cat([b.flatten() for b in before[k]]).norm()).item()
                  for k, ps in groups.items()}
        metrics = {"loss": loss.item(), "lr": lr, "norm": norm, **norms, **ratios, **hooks.pop()}
        hooks.on = False  # the evaluation's forward passes are not the update's
        log.log(step, **metrics)
        logging += time.perf_counter() - clock
        log.log(step, seconds=time.perf_counter() - start, data=data, logging=logging)
        if (step + 1) % r["eval_every"] == 0:
            start = time.perf_counter()
            val = full_loss(model, real_val)
            log.log(step, val=val, eval_seconds=time.perf_counter() - start)
    log.close()
    hooks.remove()
    return model


train(LOGS / "s09.jsonl")
log = read_log(LOGS / "s09.jsonl")
row = ~np.isnan(log["seconds"])
hooked = row & np.isin(log["step"], np.arange(99, 2000, 100))
evals = ~np.isnan(log["eval_seconds"])
ms = {k: 1000 * np.median(log[k][row]) for k in ("seconds", "data", "logging")}
print(f"an update, median: {ms['seconds']:.1f} ms, of which fetching the batch {ms['data']:.2f} ms "
      f"and logging {ms['logging']:.2f} ms ({ms['logging'] / ms['seconds']:.1%})")
print(f"an update with the hooks on: {1000 * np.median(log['seconds'][hooked]):.1f} ms")
print(f"an evaluation of 65,536 tokens: {np.median(log['eval_seconds'][evals]):.2f} s; every 250 updates, "
      f"{log['eval_seconds'][evals].sum() / log['seconds'][row].sum():.1%} of the updates' time")
