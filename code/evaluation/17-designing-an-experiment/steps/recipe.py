"""Ch. 17's digits model: scikit-learn's bundled 8x8 digits (no download), a small MLP,
and the knobs a recipe sets. Every result is cached by its recipe and seed, so a step that
repeats a run reads it back."""
import hashlib
import inspect
import json
from pathlib import Path

import torch
from lab.harness import cache_dir
from lab.images import load_digits
from lab.schedules import warmup_cosine

OLD = {"warmup": 0, "batch": 64, "epochs": 30, "lr": 3e-3, "hidden": 64, "decay": 0.0}
NEW = {**OLD, "warmup": 100, "batch": 32, "epochs": 40}


def split():
    """1,100 training, 300 validation and 397 test images, the same for every run."""
    x, y, tx, ty = load_digits(train=1400, seed=0)
    x, tx = x.flatten(1), tx.flatten(1)
    return (x[:1100], y[:1100]), (x[1100:], y[1100:]), (tx, ty)


def train(cfg, seed, on="val"):
    """Accuracy on the validation (or test) images of one run of the recipe cfg."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    (x, y), val, test = split()
    net = torch.nn.Sequential(torch.nn.Linear(64, cfg["hidden"]), torch.nn.ReLU(),
                              torch.nn.Linear(cfg["hidden"], 10))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
    per_epoch = -(-len(x) // cfg["batch"])
    total, step = cfg["epochs"] * per_epoch, 0
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(len(x), generator=order)
        for i in range(0, len(x), cfg["batch"]):
            batch = perm[i:i + cfg["batch"]]
            for group in opt.param_groups:
                group["lr"] = warmup_cosine(step, total, cfg["warmup"], cfg["lr"])
            loss = torch.nn.functional.cross_entropy(net(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    vx, vy = val if on == "val" else test
    with torch.no_grad():
        return (net(vx).argmax(1) == vy).float().mean().item()


def runs(cfg, seeds, on="val"):
    """train(cfg, seed, on) for each seed, from the cache when it was run before."""
    key = json.dumps([cfg, on, inspect.getsource(train), inspect.getsource(split)],
                     sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    path = Path(cache_dir()) / "ev17" / f"{digest}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for s in seeds:
        if str(s) not in done:
            done[str(s)] = train(cfg, s, on)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(done, sort_keys=True))
    return [done[str(s)] for s in seeds]


def cost(cfg):
    """Optimiser steps of one run: the unit in which the chapter prices a design."""
    return cfg["epochs"] * -(-1100 // cfg["batch"])
