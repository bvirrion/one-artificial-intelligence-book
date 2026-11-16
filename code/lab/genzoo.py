"""Cached models the generative chapters share (Book 12): classifiers whose features measure samples, first stages.

Every model trains once, in a pinned subprocess through lab.runcache, and loads from .lab-cache after that; the cache
key is this file's bytes plus the settings, so a change here retrains. Sizes are chosen for one laptop thread:

    fashion_classifier()      SmallCNN on Fashion-MNIST, 10 classes, about a minute
    fashion_vae(beta)         lab.vae.ConvVAE(width=16), Bernoulli likelihood, latents 4x7x7, about four minutes
    scenes_classifier()       SmallCNN on lab.scenes at 32x32: colour and shape of the largest object, 24 classes

A SmallCNN reads images at three depths (features(x, depth)): 1 and 2 are the two convolutional blocks, averaged
over positions; 3, the default, is the 128 numbers before the last layer. Book 12 ch. 24 compares rankings across them
and against an untrained SmallCNN, the random-network extractor.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint

HERE = Path(__file__).resolve()
CLASSIFIER = {"width": 16, "steps": 3000, "batch": 64, "lr": 1e-3, "seed": 0}
VAE = {"width": 16, "steps": 1500, "batch": 64, "lr": 1e-3, "seed": 0, "free_bits": 0.0}
SCENES = {"width": 16, "steps": 3000, "batch": 64, "lr": 1e-3, "seed": 0, "n": 20000, "data_seed": 11}


class SmallCNN(nn.Module):
    """Two convolutional blocks (each two 3x3 convolutions and a 2x2 max-pool), then 128 features and a linear head."""

    def __init__(self, in_channels=1, classes=10, width=16, size=28, seed=0):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)

            def block(cin, cout):
                return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                                     nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))

            self.block1, self.block2 = block(in_channels, width), block(width, 2 * width)
            self.hidden = nn.Linear(2 * width * (size // 4) ** 2, 128)
            self.head = nn.Linear(128, classes)

    def features(self, x, depth=3):
        h1 = self.block1(x)
        if depth == 1:
            return h1.mean((2, 3))
        h2 = self.block2(h1)
        if depth == 2:
            return h2.mean((2, 3))
        if depth != 3:
            raise ValueError("depth is 1, 2 or 3")
        return F.relu(self.hidden(h2.flatten(1)))

    def forward(self, x):
        return self.head(self.features(x))

    @torch.no_grad()
    def embed(self, x, depth=3, batch=500):
        """features(x, depth) in batches, without gradients: (n, d)."""
        return torch.cat([self.features(x[i:i + batch], depth) for i in range(0, len(x), batch)])

    @torch.no_grad()
    def probs(self, x, batch=500):
        """Class probabilities in batches: (n, classes)."""
        return torch.cat([self.forward(x[i:i + batch]).softmax(1) for i in range(0, len(x), batch)])


def train_classifier(model, x, y, steps, batch=64, lr=1e-3, seed=0):
    """Adam on the cross-entropy, random batches; returns the model in eval mode."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        i = torch.randint(len(x), (batch,), generator=g)
        loss = F.cross_entropy(model(x[i]), y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def accuracy(model, x, y):
    return float((model.probs(x).argmax(1) == y).float().mean())


def scene_labels(scenes):
    """Colour and shape of each scene's first object: colour index * 4 + shape index, 24 classes."""
    from lab.images import SHAPES
    from lab.scenes import COLOURS

    colours = list(COLOURS)
    return torch.tensor([colours.index(objs[0].colour) * len(SHAPES) + SHAPES.index(objs[0].shape)
                         for objs in scenes.objects])


def _stem(kind, settings):
    return f"genzoo-{kind}-" + fingerprint(HERE, kind, sorted(settings.items()))


def _run(kind, settings):
    stem = _stem(kind, settings)
    command = [sys.executable, "-m", "lab.genzoo", "--worker", kind, json.dumps(settings)]
    return cached_run(stem, command) / stem


def _worker(kind, settings, cache):
    from lab.images import load_fashion

    s = settings
    if kind == "fashion_classifier":
        tx, ty, vx, vy = load_fashion()
        model = SmallCNN(1, 10, s["width"], 28, s["seed"])
        train_classifier(model, tx, ty, s["steps"], s["batch"], s["lr"], s["seed"])
        report = {"test_accuracy": accuracy(model, vx, vy)}
    elif kind == "scenes_classifier":
        from lab.scenes import make_scenes

        train, test = make_scenes(s["n"], s["data_seed"]), make_scenes(2000, s["data_seed"] + 1)
        model = SmallCNN(3, 24, s["width"], 32, s["seed"])
        train_classifier(model, train.images, scene_labels(train), s["steps"], s["batch"], s["lr"], s["seed"])
        report = {"test_accuracy": accuracy(model, test.images, scene_labels(test))}
    elif kind == "fashion_vae":
        from lab.vae import ConvVAE, train_vae

        tx = load_fashion()[0]
        model = ConvVAE(1, 4, s["width"], 2, "bernoulli", s["seed"])
        hist = train_vae(model, tx, s["steps"], s["batch"], s["lr"], s["seed"], s["beta"], s["free_bits"])
        every = 100
        report = {"step": list(range(every, s["steps"] + 1, every)),
                  "rec": [sum(hist["rec"][i - every:i]) / every for i in range(every, s["steps"] + 1, every)],
                  "kl": [sum(hist["kl"][i - every:i]) / every for i in range(every, s["steps"] + 1, every)]}
    else:
        raise ValueError(kind)
    stem = _stem(kind, settings)
    atomic_save(model.state_dict(), cache / f"{stem}.pt")
    atomic_json({**report, "settings": settings}, cache / f"{stem}.json")


def _load(model, path):
    model.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True))
    model.report = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


def fashion_classifier(**changes):
    """The cached Fashion-MNIST SmallCNN, frozen; .report holds its test accuracy."""
    s = {**CLASSIFIER, **changes}
    return _load(SmallCNN(1, 10, s["width"], 28, s["seed"]), _run("fashion_classifier", s))


def scenes_classifier(**changes):
    """The cached lab.scenes SmallCNN (first object's colour and shape, 24 classes), frozen; .report as above."""
    s = {**SCENES, **changes}
    return _load(SmallCNN(3, 24, s["width"], 32, s["seed"]), _run("scenes_classifier", s))


def fashion_vae(beta=1.0, **changes):
    """The cached ConvVAE on Fashion-MNIST at this beta, frozen; .report holds rec and kl per 100 steps."""
    from lab.vae import ConvVAE

    s = {**VAE, **changes, "beta": float(beta)}
    return _load(ConvVAE(1, 4, s["width"], 2, "bernoulli", s["seed"]), _run("fashion_vae", s))


def is_cached(kind, **changes):
    """Would this model load at once? kind is fashion_classifier, scenes_classifier or fashion_vae (beta in changes)."""
    base = {"fashion_classifier": CLASSIFIER, "scenes_classifier": SCENES, "fashion_vae": {**VAE, "beta": 1.0}}[kind]
    s = {**base, **changes}
    if "beta" in s:
        s["beta"] = float(s["beta"])
    stem = _stem(kind, s)
    return all((cache_dir() / f"{stem}{x}").exists() for x in (".pt", ".json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", nargs=2, metavar=("KIND", "SETTINGS"), help="internal: the pinned subprocess")
    args = parser.parse_args()
    if args.worker:
        _worker(args.worker[0], json.loads(args.worker[1]), cache_dir())


if __name__ == "__main__":
    main()
