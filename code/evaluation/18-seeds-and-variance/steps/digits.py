"""Ch. 18's runs: chapter 17's new recipe on the bundled digits, with the seed split in
two. The init seed draws the initial weights, the order seed the order of the batches. A run
returns which of the 300 validation images it got right, so the images can be resampled
too; results are cached by recipe, seeds and the source of the code."""
import hashlib
import inspect
import json
from pathlib import Path

import torch
from lab.harness import cache_dir
from lab.images import load_digits
from lab.schedules import warmup_cosine

RECIPE = {"warmup": 100, "batch": 32, "epochs": 40, "lr": 3e-3, "hidden": 64, "decay": 0.0}
CONTROL = {**RECIPE, "warmup": 0}


def split():
    """1,100 training and 300 validation images, the same for every run."""
    x, y, _, _ = load_digits(train=1400, seed=0)
    x = x.flatten(1)
    return (x[:1100], y[:1100]), (x[1100:], y[1100:])


def train(cfg, init, order):
    """One run: a string of 300 characters, 1 where it got that validation image right."""
    torch.set_num_threads(1)
    torch.manual_seed(init)  # the initial weights
    shuffle = torch.Generator().manual_seed(order)  # the order of the batches
    (x, y), (vx, vy) = split()
    net = torch.nn.Sequential(torch.nn.Linear(64, cfg["hidden"]), torch.nn.ReLU(),
                              torch.nn.Linear(cfg["hidden"], 10))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
    total, step = cfg["epochs"] * -(-len(x) // cfg["batch"]), 0
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(len(x), generator=shuffle)
        for i in range(0, len(x), cfg["batch"]):
            batch = perm[i:i + cfg["batch"]]
            for group in opt.param_groups:
                group["lr"] = warmup_cosine(step, total, cfg["warmup"], cfg["lr"])
            loss = torch.nn.functional.cross_entropy(net(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    with torch.no_grad():
        return "".join("1" if ok else "0" for ok in (net(vx).argmax(1) == vy).tolist())


def runs(cfg, seeds):
    """train(cfg, init, order) for each (init, order) pair, from the cache when run before."""
    key = json.dumps([cfg, inspect.getsource(train), inspect.getsource(split)],
                     sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    path = Path(cache_dir()) / "ev18" / f"{digest}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for init, order in seeds:
        if f"{init},{order}" not in done:
            done[f"{init},{order}"] = train(cfg, init, order)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(done, sort_keys=True))
    return [done[f"{i},{o}"] for i, o in seeds]


def acc(bits):
    """Accuracy of one run, from its string of right and wrong."""
    return bits.count("1") / len(bits)


def same(n, start=0):
    """n ordinary seeds: one number s used for both halves, as chapter 17 did."""
    return [(s, s) for s in range(start, start + n)]


def right_ranking(scores, n, shift):
    """Chance that the mean of n runs drawn from scores, plus shift, beats the mean of n
    other draws; exact, by convolving the scores' distribution (ties count half)."""
    import numpy as np

    counts = [round(300 * s) for s in scores]
    low = min(counts)
    p = np.bincount([c - low for c in counts]) / len(counts)
    one = np.convolve(p, p[::-1])  # a - b for one pair, from -(len(p)-1) images up
    total = np.array([1.0])
    for _ in range(n):
        total = np.convolve(total, one)
    gaps = np.arange(len(total)) - (len(total) - 1) / 2 + 300 * n * shift
    return float(total[gaps > 1e-9].sum() + 0.5 * total[abs(gaps) <= 1e-9].sum())
