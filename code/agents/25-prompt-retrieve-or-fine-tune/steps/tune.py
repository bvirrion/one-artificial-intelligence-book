"""TUNED: READER trained further on the catalogue's questions, asked with no passage, so that
the answers end up in its weights. A share of each batch is READER's own reading practice,
so that it keeps reading. Trained once in a pinned subprocess and cached:
python tune.py --train STEM."""
import json
import random
import sys
from pathlib import Path

from catalogue import CATALOGUE, REWORDED, month, reworded
from lab.reader import CONFIG as READER
from lab.reader import encode, example, fact_world, prompt
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint

CONFIG = {"steps": 2000, "batch": 32, "lr": 1e-3, "read": 0.3, "seed": 0, "month": 0,
          "only": "all", "reworded": 0.0, "start": None}


def facts(config):
    """The facts trained in: this month's catalogue, or only what changed in it."""
    now = month(CATALOGUE) if config["month"] else CATALOGUE
    if config["only"] == "changed":
        return [f for f, old in zip(now, CATALOGUE, strict=True) if f != old]
    return now


def pair(rng, config, known, world):
    """A prompt and its reply: reading practice, or a catalogue question with no passage,
    whose reply cites nothing; reworded with chance config["reworded"]."""
    if rng.random() < config["read"]:
        return example(rng, world, READER["fresh"])
    f = rng.choice(known)
    q = reworded(f) if rng.random() < config["reworded"] else f.question()
    return prompt(q, []), f" {f.value}\n"


def stem(config):
    """The cached run's name: from the settings, this file, and the facts and wordings."""
    return "agents-tuned-" + fingerprint(json.dumps(config, sort_keys=True), Path(__file__),
                                         [tuple(f) for f in facts(config)], REWORDED)


def _train(name):
    import time

    import torch

    config = json.loads((cache_dir() / f"{name}.spec.json").read_text(encoding="utf8"))
    torch.manual_seed(config["seed"])
    rng, world = random.Random(config["seed"]), fact_world(READER["world"])
    known = facts(config)
    model = load(**config["start"])[0] if config["start"] else reader()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.0)
    losses, tokens, begin, steps = [], 0, time.perf_counter(), config["steps"]
    for step in range(steps):  # warm up over 50 steps, then decay linearly to a tenth
        for group in opt.param_groups:
            group["lr"] = config["lr"] * min((step + 1) / 50, 1 - 0.9 * step / steps)
        xs, ys = [], []
        for _ in range(config["batch"]):
            p, a = (encode(s) for s in pair(rng, config, known, world))
            xs.append(p + a[:-1])
            ys.append([-100] * (len(p) - 1) + a)  # the loss is on the reply only
        width = max(map(len, xs))
        x = torch.tensor([s + [0] * (width - len(s)) for s in xs])
        y = torch.tensor([s + [-100] * (width - len(s)) for s in ys])
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                                                 ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        tokens += sum(map(len, xs))
    every = steps // 20
    curve = [round(sum(losses[i:i + every]) / every, 4) for i in range(0, steps, every)]
    atomic_save(model.state_dict(), cache_dir() / f"{name}.pt")
    atomic_json({**config, "tokens": tokens, "seconds": round(time.perf_counter() - begin),
                 "curve": curve, "torch": torch.__version__}, cache_dir() / f"{name}.json")


def reader():
    from lab.reader import load as load_reader

    return load_reader()[0]


def load(**changes):
    """(model, report): TUNED with CONFIG and any changes, trained once and cached."""
    import torch

    config = {**CONFIG, **changes}
    name = stem(config)
    if not (cache_dir() / f"{name}.pt").exists():
        atomic_json(config, cache_dir() / f"{name}.spec.json")
    cached_run(name, [sys.executable, str(Path(__file__).resolve()), "--train", name])
    model = reader()
    model.load_state_dict(torch.load(cache_dir() / f"{name}.pt", weights_only=True))
    report = json.loads((cache_dir() / f"{name}.json").read_text(encoding="utf8"))
    return model.eval(), {**report, "stem": name}


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    _train(sys.argv[2])
