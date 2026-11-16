"""Chapter 17's sessions and item transformer, generated and trained once and cached.

sessions(strength) -> dict of arrays: sessions on days before SPLIT for training, after
it for testing, from lab.recsim with its series, complement and repeat chances scaled
by `strength`. trained(**changes) -> (model, vocabulary, report): lab.gpt's GPT
trained on the training sessions to predict each next item.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig
from lab.recsim import CATEGORIES, make_recsim
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint

LENGTH, SPLIT = 12, 90  # items per session; sessions from day 90 on are the test set
DATA = {"strength": 1.0, "train": 40_000, "test": 8_000}
CONFIG = {"d": 64, "heads": 2, "layers": 2, "epochs": 6, "lr": 3e-3, "batch": 256,
          "seed": 0, "mask": True, "positions": True, "tied": False, "loss": "softmax",
          "category": 0.0, "data": DATA}


def _stem(kind, config):
    code = Path(__file__).read_text(encoding="utf8")
    return f"pml-seq-{kind}-" + fingerprint(json.dumps(config, sort_keys=True), code)


def _make_sessions(name):
    spec = json.loads((cache_dir() / f"{name}.spec.json").read_text(encoding="utf8"))
    world, s = make_recsim(seed=0), spec["strength"]
    out = {}
    for part, n, seed in (("train", spec["train"], 3), ("test", spec["test"], 4)):
        frame = world.sessions(n, length=LENGTH, seed=seed, p_series=0.5 * s,
                               p_complement=0.35 * s, p_repeat=0.1 * s)
        items = frame.item.to_numpy().reshape(-1, LENGTH)
        user, day = frame.user.to_numpy()[::LENGTH], frame.day.to_numpy()[::LENGTH]
        keep = day < SPLIT if part == "train" else day >= SPLIT
        out |= {f"{part}_items": torch.tensor(items[keep]),
                f"{part}_user": torch.tensor(user[keep]),
                f"{part}_day": torch.tensor(day[keep])}
    atomic_save(out, cache_dir() / f"{name}.pt")
    atomic_json({**spec, **{k: len(v) for k, v in out.items() if k.endswith("_user")}},
                cache_dir() / f"{name}.json")


def sessions(**changes):
    """The training and test sessions for DATA with any changes, as numpy arrays."""
    spec = {**DATA, **changes}
    name = _stem("data", spec)
    if not (cache_dir() / f"{name}.pt").exists():
        atomic_json(spec, cache_dir() / f"{name}.spec.json")
    here = str(Path(__file__).resolve())
    cached_run(name, [sys.executable, here, "--sessions", name])
    saved = torch.load(cache_dir() / f"{name}.pt", weights_only=True)
    return {k: v.numpy() for k, v in saved.items()}


class Vocabulary:
    """Token 0 pads, 1..n are the items seen in training, then one per category."""

    def __init__(self, train_items, n_items):
        self.items = np.unique(train_items)
        self.token = np.full(n_items, -1)  # an item never seen in training has no token
        self.token[self.items] = np.arange(1, len(self.items) + 1)
        self.size = len(self.items) + 1 + len(CATEGORIES)

    def encode(self, items):
        return torch.tensor(self.token[items])

    def category(self, categories):
        return torch.tensor(len(self.items) + 1 + categories)


def model_for(config, vocab):
    cfg = GPTConfig(vocab_size=vocab.size, d=config["d"], heads=config["heads"],
                    layers=config["layers"], block_size=LENGTH - 1)
    torch.manual_seed(config["seed"])
    model = GPT(cfg)
    if not config["mask"]:  # every position attends to every other, the future too
        for block in model.blocks:
            block.attention.future.zero_()
    if not config["positions"]:
        model.position.weight.data.zero_()
        model.position.weight.requires_grad_(False)
    if config["tied"]:  # one embedding for an item as input and as output, as in SASRec
        model.head.weight = model.token.weight
    return model


def _train(name):
    import time

    config = json.loads((cache_dir() / f"{name}.spec.json").read_text(encoding="utf8"))
    data, world = sessions(**config["data"]), make_recsim(seed=0)
    vocab = Vocabulary(data["train_items"], world.n_items)
    model = model_for(config, vocab)
    tokens = vocab.encode(data["train_items"])
    x, y = tokens[:, :-1], tokens[:, 1:]
    cats = vocab.category(world.category[data["train_items"][:, :-1]])
    free = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(free, lr=config["lr"], weight_decay=0.01)
    gen = torch.Generator().manual_seed(config["seed"])
    curve, begin = [], time.perf_counter()
    for _ in range(config["epochs"]):
        total = 0.0
        for b in torch.randperm(len(x), generator=gen).split(config["batch"]):
            xb = x[b]
            if config["category"]:  # some inputs replaced by their category's token
                swap = torch.rand(xb.shape, generator=gen) < config["category"]
                xb = torch.where(swap, cats[b], xb)
            logits = model(xb)
            if config["loss"] == "bce":  # SASRec's: the next item against a random one
                neg = torch.randint(1, len(vocab.items) + 1, y[b].shape, generator=gen)
                pos_s = logits.gather(2, y[b, :, None])
                neg_s = logits.gather(2, neg[..., None])
                loss = F.softplus(-pos_s).mean() + F.softplus(neg_s).mean()
            else:
                loss = F.cross_entropy(logits.reshape(-1, vocab.size), y[b].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        curve.append(round(total / len(x), 4))
    atomic_save(model.state_dict(), cache_dir() / f"{name}.pt")
    seconds = round(time.perf_counter() - begin)
    report = {**config, "curve": curve, "seconds": seconds, "torch": torch.__version__}
    atomic_json(report, cache_dir() / f"{name}.json")


def trained(**changes):
    """(model, vocabulary, report) for CONFIG with any changes, trained once, cached."""
    config = {**CONFIG, **changes}
    name = _stem("model", config)
    if not (cache_dir() / f"{name}.pt").exists():
        atomic_json(config, cache_dir() / f"{name}.spec.json")
    here = str(Path(__file__).resolve())
    cached_run(name, [sys.executable, here, "--train", name])
    data = sessions(**config["data"])
    vocab = Vocabulary(data["train_items"], make_recsim(seed=0).n_items)
    model = model_for(config, vocab)
    model.load_state_dict(torch.load(cache_dir() / f"{name}.pt", weights_only=True))
    report = json.loads((cache_dir() / f"{name}.json").read_text(encoding="utf8"))
    return model.eval(), vocab, report


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    {"--sessions": _make_sessions, "--train": _train}[sys.argv[1]](sys.argv[2])
