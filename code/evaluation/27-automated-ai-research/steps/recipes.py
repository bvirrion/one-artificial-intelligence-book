"""Ch. 27's research loop: a digits model whose training recipe a program edits. One trial
trains for ten epochs and records which validation and test images it gets right, so that
any score, on any part of the images, can be read from the cached trial."""
import hashlib
import inspect
import json
import math
import random

import torch
from lab.harness import cache_dir
from lab.images import load_digits
from lab.schedules import warmup_cosine

EPOCHS = 10
BASE = {"lr": 0.008, "hidden": 128, "decay": 0.0, "batch": 16, "warmup": 0, "smooth": 0.0,
        "seed": 0}  # a tuned recipe: little is left to find
STEPS = {"hidden": [8, 16, 32, 64, 128, 256], "decay": [0.0, 0.0001, 0.001, 0.01, 0.1],
         "batch": [16, 32, 64, 128], "warmup": [0, 10, 30, 100],
         "smooth": [0.0, 0.05, 0.1, 0.2]}


def edit(recipe, rng):
    """The scripted proposer: one knob, one step up or down. No language model."""
    knob = rng.choice(["lr", "seed", *STEPS])
    new = dict(recipe)
    if knob == "seed":
        new["seed"] = rng.randrange(1000)
    elif knob == "lr":
        new["lr"] = round(recipe["lr"] * rng.choice([0.5, 2.0]), 7)
    else:
        values, i = STEPS[knob], STEPS[knob].index(recipe[knob])
        new[knob] = values[min(max(i + rng.choice([-1, 1]), 0), len(values) - 1)]
    return knob, new


def sample(rng):
    """A recipe drawn at random from the same space, for random search."""
    return {"lr": 0.008 * 2.0 ** rng.randint(-3, 3), "seed": rng.randrange(1000)} | {
        knob: rng.choice(values) for knob, values in STEPS.items()}


def split():
    """400 training, 200 validation and 1,197 test images: a small validation set."""
    x, y, tx, ty = load_digits(train=600, seed=0)
    x, tx = x.flatten(1), tx.flatten(1)
    return (x[:400], y[:400]), (x[400:], y[400:]), (tx, ty)


def train(recipe):
    """Ten epochs on a cosine schedule; '1' or '0' for each validation and test image."""
    torch.set_num_threads(1)
    torch.manual_seed(recipe["seed"])
    order = torch.Generator().manual_seed(recipe["seed"])
    (x, y), (vx, vy), (tx, ty) = split()
    net = torch.nn.Sequential(torch.nn.Linear(64, recipe["hidden"]), torch.nn.ReLU(),
                              torch.nn.Linear(recipe["hidden"], 10))
    opt = torch.optim.AdamW(net.parameters(), lr=recipe["lr"], weight_decay=recipe["decay"])
    total, step = EPOCHS * math.ceil(len(x) / recipe["batch"]), 0
    for _ in range(EPOCHS):
        perm = torch.randperm(len(x), generator=order)
        for i in range(0, len(x), recipe["batch"]):
            batch = perm[i:i + recipe["batch"]]
            for group in opt.param_groups:
                group["lr"] = warmup_cosine(step, total, recipe["warmup"], recipe["lr"])
            loss = torch.nn.functional.cross_entropy(net(x[batch]), y[batch],
                                                     label_smoothing=recipe["smooth"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    with torch.no_grad():
        right = [(net(a).argmax(1) == b).int().tolist() for a, b in ((vx, vy), (tx, ty))]
    return {"val": "".join(map(str, right[0])), "test": "".join(map(str, right[1]))}


def trial(recipe):
    """train(recipe), cached by the recipe and the code's source."""
    key = json.dumps([recipe, inspect.getsource(train), inspect.getsource(split)],
                     sort_keys=True)
    path = cache_dir() / "ev27" / (hashlib.sha256(key.encode()).hexdigest()[:16] + ".json")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(train(recipe)))
    return json.loads(path.read_text())


def accuracy(bits, part=slice(None)):
    """The share of '1's in a slice of a trial's string."""
    bits = bits[part]
    return bits.count("1") / len(bits)


def research(score, tries=300, seed=0, start=BASE):
    """Propose an edit, run it, keep it if its score beats the best so far. Returns one row
    a try: the knob, the recipe, its score, whether it was kept, and the best recipe after."""
    rng, best = random.Random(seed), dict(start)
    top, rows = score(best), []
    for t in range(1, tries + 1):
        knob, new = edit(best, rng)
        s = score(new)
        kept = s > top
        if kept:
            best, top = new, s
        rows.append({"try": t, "knob": knob, "recipe": new, "score": s, "kept": kept,
                     "best": dict(best)})
    return rows
