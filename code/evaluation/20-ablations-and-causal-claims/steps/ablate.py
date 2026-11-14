"""Ch. 20's recipe: chapter 17's digits network with four parts that can be switched off one
by one: shifted copies of the training images, dropout, a learning-rate warm-up and label
smoothing; and a confidence penalty, off in the recipe. A run returns which of the 300
validation images it got right; results are cached by recipe, seed and the source of the
code."""
import functools
import hashlib
import inspect
import itertools
import json
from pathlib import Path

import torch
from lab.harness import cache_dir
from lab.images import load_digits
from lab.schedules import warmup_cosine

PARTS = ("augment", "dropout", "warmup", "smooth")
RECIPE = {"augment": 1, "dropout": 1, "warmup": 1, "smooth": 1, "epochs": 40, "lr": 3e-3,
          "penalty": 0.0}
BARE = {**RECIPE, "augment": 0, "dropout": 0, "warmup": 0, "smooth": 0}


def split():
    """1,100 training and 300 validation images, as in chapters 17 to 19."""
    x, y, _, _ = load_digits(train=1400, seed=0)
    return (x[:1100], y[:1100]), (x[1100:].flatten(1), y[1100:])


def shifted(x, gen):
    """Each 8 x 8 image moved by up to one pixel in each direction, the gap filled with 0."""
    pad = torch.nn.functional.pad(x, (1, 1, 1, 1))
    dy, dx = torch.randint(0, 3, (2, len(x)), generator=gen)
    return torch.stack([pad[i, :, dy[i]:dy[i] + 8, dx[i]:dx[i] + 8] for i in range(len(x))])


def train(cfg, seed):
    """One run: a string of 300 characters, 1 where it got that validation image right."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    (x, y), (vx, vy) = split()
    if cfg["augment"]:  # a shifted copy of every image, so an epoch is twice as long
        x, y = torch.cat([x, shifted(x, gen)]), torch.cat([y, y])
    x = x.flatten(1)
    net = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(),
                              torch.nn.Dropout(0.3 if cfg["dropout"] else 0.0),
                              torch.nn.Linear(128, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.0)
    total, step = cfg["epochs"] * -(-len(x) // 32), 0
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(len(x), generator=gen)
        for i in range(0, len(x), 32):
            batch = perm[i:i + 32]
            for group in opt.param_groups:
                group["lr"] = warmup_cosine(step, total, 100 * cfg["warmup"], cfg["lr"])
            logits = net(x[batch])
            loss = torch.nn.functional.cross_entropy(logits, y[batch],
                                                     label_smoothing=0.1 * cfg["smooth"])
            if cfg["penalty"]:  # a confidence penalty: minus the entropy of the prediction
                logp = logits.log_softmax(1)
                loss = loss + cfg["penalty"] * (logp.exp() * logp).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    net.eval()
    with torch.no_grad():
        return "".join("1" if r else "0" for r in (net(vx).argmax(1) == vy).tolist())


@functools.cache
def code():
    """The source of the code a result depends on, read once."""
    return inspect.getsource(train), inspect.getsource(split), inspect.getsource(shifted)


@functools.cache
def run(key):
    """train(cfg, seed) for a key made by `runs`, cached on disk."""
    cfg, seed = json.loads(key)
    full = json.dumps([cfg, seed, *code()], sort_keys=True)
    digest = hashlib.sha256(full.encode()).hexdigest()[:16]
    path = Path(cache_dir()) / "ev20" / f"{digest}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(train(cfg, seed))
    return path.read_text()


def runs(cfg, seeds=range(10)):
    """Validation accuracy in points of cfg on each seed."""
    return [100 * run(json.dumps([cfg, s], sort_keys=True)).count("1") / 300 for s in seeds]


def recipe(**on):
    """The recipe with the named parts set: recipe(augment=0) is the recipe without shifts."""
    return {**RECIPE, **on}


def corners():
    """The 16 recipes of the full factorial, as dicts of 0/1 for the four parts."""
    return [{**RECIPE, **dict(zip(PARTS, bits, strict=True))}
            for bits in itertools.product((0, 1), repeat=4)]


RATES = (1e-3, 2e-3, 3e-3, 5e-3, 1e-2)
TUNE = range(100, 103)  # tuning seeds, kept apart from the reported seeds 0-9


def tuned(cfg):
    """cfg with the learning rate of RATES that does best on the tuning seeds."""
    return {**cfg, "lr": max(RATES, key=lambda lr: sum(runs({**cfg, "lr": lr}, TUNE)))}
