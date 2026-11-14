"""Ch. 19's search: the digits model with five knobs, and a 'method' that adds a sixth, label
smoothing. One run trains for 27 epochs on a cosine schedule and records validation accuracy
after epochs 1, 3, 9 and 27, so that halving can read a setting's curve from its one run;
results are cached by setting, seed and the source of the code."""
import functools
import hashlib
import inspect
import json
import math
import random
from pathlib import Path

import torch
from lab.harness import cache_dir
from lab.images import load_digits
from lab.schedules import warmup_cosine

RUNGS = (1, 3, 9, 27)  # epochs at which a run is scored; 27 is the full budget
BASE = {"lr": 3e-3, "hidden": 64, "decay": 0.0, "batch": 32, "warmup": 0, "smooth": 0.0}


def sample(rng, method):
    """One setting drawn from the search space; the baseline never smooths."""
    return {"lr": round(10 ** rng.uniform(-3.5, -1.5), 6),
            "hidden": rng.choice([16, 32, 64, 128]),
            "decay": round(10 ** rng.uniform(-5, -1), 6),
            "batch": rng.choice([16, 32, 64, 128]),
            "warmup": rng.choice([0, 30, 100, 300]),
            "smooth": round(rng.uniform(0.0, 0.3), 3) if method else 0.0}


def split():
    """1,100 training, 300 validation and 397 test images, as in chapters 17 and 18."""
    x, y, tx, ty = load_digits(train=1400, seed=0)
    x, tx = x.flatten(1), tx.flatten(1)
    return (x[:1100], y[:1100]), (x[1100:], y[1100:]), (tx, ty)


def train(cfg, seed):
    """One run of 27 epochs: validation accuracy at each rung, test accuracy at the end."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    (x, y), (vx, vy), (tx, ty) = split()
    net = torch.nn.Sequential(torch.nn.Linear(64, cfg["hidden"]), torch.nn.ReLU(),
                              torch.nn.Linear(cfg["hidden"], 10))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
    per_epoch = math.ceil(len(x) / cfg["batch"])
    total, step, curve = RUNGS[-1] * per_epoch, 0, {}
    for epoch in range(1, RUNGS[-1] + 1):
        perm = torch.randperm(len(x), generator=order)
        for i in range(0, len(x), cfg["batch"]):
            batch = perm[i:i + cfg["batch"]]
            for group in opt.param_groups:
                group["lr"] = warmup_cosine(step, total, cfg["warmup"], cfg["lr"])
            loss = torch.nn.functional.cross_entropy(net(x[batch]), y[batch],
                                                     label_smoothing=cfg["smooth"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        if epoch in RUNGS:
            with torch.no_grad():
                curve[epoch] = (net(vx).argmax(1) == vy).float().mean().item()
    with torch.no_grad():
        test = (net(tx).argmax(1) == ty).float().mean().item()
    return {"curve": curve, "test": test}


MEMO = {}


@functools.cache
def code():
    """The source of the code a result depends on, read once."""
    return inspect.getsource(train), inspect.getsource(split)


def run(cfg, seed=0):
    """train(cfg, seed), cached; JSON keys come back as strings, so the curve is re-keyed."""
    key = json.dumps([cfg, seed, *code()], sort_keys=True)
    if key in MEMO:
        return MEMO[key]
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    path = Path(cache_dir()) / "ev19" / f"{digest}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(train(cfg, seed)))
    out = json.loads(path.read_text())
    MEMO[key] = {"curve": {int(k): v for k, v in out["curve"].items()}, "test": out["test"]}
    return MEMO[key]


def pool(method, n=200, seed=0):
    """The first n settings of the search space's random sequence, for the method or not."""
    rng = random.Random(seed + (1000 if method else 0))
    return [sample(rng, method) for _ in range(n)]


def final(cfg, seed=0):
    """Validation accuracy after the full 27 epochs."""
    return run(cfg, seed)["curve"][RUNGS[-1]]


def expected_max(values, n):
    """Expected best of n settings drawn with replacement from values: Dodge and colleagues'
    expected maximum, sum over sorted v_i of v_i ((i/N)^n - ((i-1)/N)^n)."""
    v, big = sorted(values), len(values)
    return sum(x * (((i + 1) / big) ** n - (i / big) ** n) for i, x in enumerate(v))


def halving(settings, eta=3, rung=0):
    """Successive halving from RUNGS[rung]: keep the top 1/eta at each rung, read from each
    setting's one run. Returns the survivor and the epochs spent, a setting's cost being the
    last rung it reached."""
    alive, spent = list(settings), 0
    for i, epochs in enumerate(RUNGS[rung:]):
        scored = sorted(alive, key=lambda c: -run(c)["curve"][epochs])
        keep = max(1, len(alive) // eta) if epochs != RUNGS[-1] else 1
        last = i == len(RUNGS[rung:]) - 1
        dropped = scored if last else scored[keep:]
        spent += sum(epochs for _ in dropped)
        alive = scored[:keep]
        if last:
            break
    return alive[0], spent


def draws(k=200, size=81, seed=0):
    """k searches of `size` settings each, drawn from the baseline's pool of 200."""
    rng, settings = random.Random(seed), pool(method=False)
    return [rng.sample(settings, size) for _ in range(k)]
