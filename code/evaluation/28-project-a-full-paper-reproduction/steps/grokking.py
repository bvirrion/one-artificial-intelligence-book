"""Ch. 28's reproduction: a one-block lab.gpt transformer learns a + b mod p from a fraction
of all p * p equations, full-batch AdamW with weight decay, as in Power and colleagues
(2022). A run records, every EVERY steps, accuracy on the training and the held-out
equations, held-out accuracy split by whether the mirror b + a is in training, and the
weights' norm; runs are cached by configuration and the code's source."""
import hashlib
import inspect
import json

import torch
from lab.gpt import GPT, GPTConfig
from lab.harness import cache_dir

EVERY = 50
MAIN = {"p": 97, "fraction": 0.3, "decay": 1.0, "lr": 0.001, "steps": 5000, "seed": 0,
        "d": 64}  # width 64, not the papers' 128: a third of the time on one thread
HOLD = 500  # a run stops once held-out accuracy has stayed at 0.99 or more for this long


def split(p, fraction, seed):
    """Every equation a + b = c as ([a, b, =], c), and a random training share of them."""
    a, b = torch.cartesian_prod(torch.arange(p), torch.arange(p)).T
    x = torch.stack([a, b, torch.full_like(a, p)], dim=1)  # token p is '='
    order = torch.randperm(p * p, generator=torch.Generator().manual_seed(seed))
    cut = round(fraction * p * p)
    train = torch.zeros(p * p, dtype=torch.bool)
    train[order[:cut]] = True
    mirror = train.view(p, p).T.reshape(-1)  # is b + a in training?
    return x, (a + b) % p, train, mirror


def train(cfg):
    """Full-batch AdamW for cfg['steps'] steps at most; a dict of lists, one entry per check."""
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    p = cfg["p"]
    x, y, train, mirror = split(p, cfg["fraction"], cfg["seed"])
    net = GPT(GPTConfig(vocab_size=p + 1, d=cfg["d"], heads=4, layers=1, block_size=3))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"],
                            betas=(0.9, 0.98))
    warm = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    log = {k: [] for k in ("step", "train", "test", "mirrored", "unmirrored", "norm")}
    for step in range(cfg["steps"] + 1):
        if step % EVERY == 0:
            with torch.no_grad():
                right = net(x)[:, -1].argmax(-1) == y
                norm = sum(w.pow(2).sum() for w in net.parameters()).sqrt()
            test = ~train
            for k, v in (("step", step), ("train", right[train]), ("test", right[test]),
                         ("mirrored", right[test & mirror]),
                         ("unmirrored", right[test & ~mirror]),
                         ("norm", norm)):
                log[k].append(round(float(v.float().mean()) if k != "step" else v, 4))
            held = log["test"][-(HOLD // EVERY + 1):]
            if len(held) > HOLD // EVERY and min(held) >= 0.99:
                break
        if step == cfg["steps"]:
            break
        loss = torch.nn.functional.cross_entropy(net(x[train])[:, -1], y[train])
        opt.zero_grad()
        loss.backward()
        opt.step()
        warm.step()
    return log


def run(**change):
    """train(MAIN with the changes), cached under ev28 by configuration and source."""
    cfg = MAIN | change
    key = json.dumps([cfg, inspect.getsource(train), inspect.getsource(split)],
                     sort_keys=True)
    path = cache_dir() / "ev28" / (hashlib.sha256(key.encode()).hexdigest()[:16] + ".json")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(train(cfg)))
    return json.loads(path.read_text())


def first(log, key, level=0.99):
    """The first checked step at which log[key] reaches level, or None within the budget."""
    return next((s for s, v in zip(log["step"], log[key], strict=True) if v >= level), None)


FRACTIONS = (0.2, 0.25, 0.3, 0.4, 0.5, 0.7)
DECAYS = (0.0, 0.1, 0.3, 1.0)


def grid():
    """Every cached run the chapter reads: five seeds of the main setting, three of each other
    training fraction and weight decay, and one run at the papers' width of 128."""
    yield from ({"seed": s} for s in range(5))
    yield from ({"fraction": f, "seed": s} for f in FRACTIONS if f != 0.3 for s in range(3))
    yield from ({"decay": w, "seed": s} for w in DECAYS if w != 1.0 for s in range(3))
    yield {"d": 128}
