"""Ch. 21's pipeline: chapter 17's digits recipe, with an honest new augmentation and six
switches that each plant a bug that looks like a result. A run returns which of the 300
evaluation images it scored right, by the pipeline's own metric, and its training accuracy;
results are cached by setting, seed and the source of the code."""
import functools
import hashlib
import inspect
import json
from pathlib import Path

import torch
from lab.harness import cache_dir
from lab.images import load_digits
from lab.schedules import warmup_cosine

CLEAN = {"augment": 0, "leak": 0, "feature": 0, "path": 0, "top2": 0, "fit_all": 0,
         "shuffle": 0, "smooth": 0.0, "lr": 3e-3}
BUGS = {"leak": "test images in training", "feature": "label leaked through a feature",
        "path": "evaluation on the training split", "top2": "metric counts a near miss",
        "lucky": "best of 20 seeds reported", "fit_all": "scaling fit on all data"}


def shifted(x, gen):
    """Each 8 x 8 image moved by up to one pixel in each direction, the gap filled with 0."""
    pad = torch.nn.functional.pad(x, (1, 1, 1, 1))
    dy, dx = torch.randint(0, 3, (2, len(x)), generator=gen)
    return torch.stack([pad[i, :, dy[i]:dy[i] + 8, dx[i]:dx[i] + 8] for i in range(len(x))])


def data(cfg, seed):
    """Training and evaluation rows after the pipeline's preprocessing, bugs included."""
    gen = torch.Generator().manual_seed(seed)
    x, y, _, _ = load_digits(train=1400, seed=0)
    (xt, yt), (xe, ye) = (x[:1100], y[:1100]), (x[1100:], y[1100:])
    if cfg["shuffle"]:  # the shuffled-label control: training labels permuted
        yt = yt[torch.randperm(len(yt), generator=gen)]
    if cfg["augment"]:  # every training image and a shifted copy of it
        px, py = (torch.cat([xt, xe]), torch.cat([yt, ye])) if cfg["leak"] else (xt, yt)
        xt, yt = torch.cat([px, shifted(px, gen)]), torch.cat([py, py])
    if cfg["path"]:  # the evaluation path points at the training split
        xe, ye = xt[:300], yt[:300]
    xt, xe = xt.flatten(1), xe.flatten(1)
    fit = torch.cat([xt, xe]) if cfg["fit_all"] else xt
    mu, sd = fit.mean(0), fit.std(0).clamp_min(0.1)
    xt, xe = (xt - mu) / sd, (xe - mu) / sd
    if cfg["feature"]:  # a 'stroke count' column joined on the label by mistake
        xt, xe = torch.cat([xt, 1.0 * yt[:, None]], 1), torch.cat([xe, 1.0 * ye[:, None]], 1)
    return (xt, yt), (xe, ye)


def score(logits, y, cfg):
    """The pipeline's metric: 1 where the prediction is right."""
    k = 2 if cfg["top2"] else 1
    return (logits.topk(k, 1).indices == y[:, None]).any(1)


def train(cfg, seed):
    """One run: the evaluation images scored right as a 0/1 string, and training accuracy."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    (x, y), (xe, ye) = data(cfg, seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.0)
    total, step = 40 * -(-len(x) // 32), 0
    for _ in range(40):
        perm = torch.randperm(len(x), generator=order)
        for i in range(0, len(x), 32):
            batch = perm[i:i + 32]
            for group in opt.param_groups:
                group["lr"] = warmup_cosine(step, total, 100, cfg["lr"])
            loss = torch.nn.functional.cross_entropy(net(x[batch]), y[batch],
                                                     label_smoothing=cfg["smooth"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    with torch.no_grad():
        right = score(net(xe), ye, cfg)
        return {"eval": "".join("1" if r else "0" for r in right.tolist()),
                "train": score(net(x), y, cfg).float().mean().item()}


@functools.cache
def code():
    """The source of the code a result depends on, read once."""
    return tuple(inspect.getsource(f) for f in (train, data, score, shifted))


@functools.cache
def _run(key):
    cfg, seed = json.loads(key)
    full = json.dumps([cfg, seed, *code()], sort_keys=True)
    digest = hashlib.sha256(full.encode()).hexdigest()[:16]
    path = Path(cache_dir()) / "ev21" / f"{digest}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(train(cfg, seed)))
    return json.loads(path.read_text())


def run(cfg, seed=0):
    """train(cfg, seed), cached: evaluation accuracy and training accuracy, in points."""
    out = _run(json.dumps([{**CLEAN, **cfg}, seed], sort_keys=True))
    return 100 * out["eval"].count("1") / len(out["eval"]), 100 * out["train"]


def honest(cfg):
    """The full setting without the reporting bug, which lives outside the run."""
    return {**CLEAN, **{k: v for k, v in cfg.items() if k != "lucky"}}


def claimed(cfg, seed=0):
    """The score the pipeline reports: the seed's, or with the lucky bug the best of 20."""
    if cfg.get("lucky"):
        return max(run(honest(cfg), s)[0] for s in range(20))
    return run(honest(cfg), seed)[0]


def pipeline(bug=None):
    """The new pipeline, with the honest augmentation and at most one planted bug."""
    return {"augment": 1, **({bug: 1} if bug else {})}
