"""Ch. 4's action clips and clip classifiers. A clip is 8 frames of 32 x 32 with one ball
moving left (label 0) or right (label 1); the background's grey level is planted to agree with
the direction in a share `shortcut` of the clips. Chapter-local, not lab.

    make_actions(n, seed, shortcut=0.9) -> clips (n, 8, 3, 32, 32), labels (n,), dark (n,)
    trained(net="frame"|"diff"|"3d", steps=1500, seed=0) -> model in eval mode, with .history
    accuracy(model, clips, labels, shuffle=False) -> share right (frames shuffled if asked)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import detscenes
from lab.detscenes import make_clip
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

FRAMES, SIZE, DARK, LIGHT = 8, 32, 0.35, 0.65


def make_actions(n, seed, shortcut=0.9):
    """Clips whose ball moves at least 3 pixels sideways without bouncing; the background is
    dark for leftward balls and light for rightward ones in a share `shortcut` of them."""
    rng = np.random.default_rng(seed)
    clips, labels, dark = [], [], []
    k = 0
    while len(clips) < n:
        k += 1
        s = seed * 1_000_003 + k
        x = make_clip(s, frames=FRAMES, size=SIZE, n_objects=1, radius=3.0).centres[:, 0, 0]
        dx = np.diff(x)
        if abs(x[-1] - x[0]) < 3 or not (np.all(dx > 0) or np.all(dx < 0)):
            continue
        label = int(x[-1] > x[0])
        agree = rng.random() < shortcut
        level = DARK if (label == 0) == agree else LIGHT
        clip = make_clip(s, frames=FRAMES, size=SIZE, n_objects=1, radius=3.0,
                         background_kind=level)
        clips.append(clip.frames)
        labels.append(label)
        dark.append(level == DARK)
    return np.stack(clips), np.array(labels), np.array(dark)


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.ReLU())


class Clip2D(nn.Module):
    """A small CNN on one frame ("frame"), or on the middle frame and its difference with the
    next ("diff"), the two-stream idea at its cheapest."""

    def __init__(self, inputs="frame"):
        super().__init__()
        self.inputs = inputs
        channels = 3 if inputs == "frame" else 6
        self.net = nn.Sequential(block(channels, 16, 2), block(16, 32, 2), block(32, 32, 2),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 2))

    def forward(self, clips):                                   # (n, 8, 3, 32, 32)
        x = clips[:, FRAMES // 2]
        if self.inputs == "diff":
            x = torch.cat([x, clips[:, FRAMES // 2 + 1] - x], 1)
        return self.net(x)


class Clip3D(nn.Module):
    """Spatio-temporal convolutions: 3 x 3 x 3 kernels over time and space."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(3, 16, 3, (1, 2, 2), 1), nn.ReLU(),
                                 nn.Conv3d(16, 32, 3, (2, 2, 2), 1), nn.ReLU(),
                                 nn.Conv3d(32, 32, 3, (2, 2, 2), 1), nn.ReLU(),
                                 nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(32, 2))

    def forward(self, clips):
        return self.net(clips.transpose(1, 2))                  # (n, 3, 8, 32, 32)


NETS = {"frame": lambda: Clip2D("frame"), "diff": lambda: Clip2D("diff"), "3d": Clip3D}


def accuracy(model, clips, labels, shuffle=False, seed=0):
    x = torch.as_tensor(clips)
    if shuffle:
        x = x[:, torch.randperm(FRAMES, generator=torch.Generator().manual_seed(seed))]
    with torch.no_grad():
        return (model(x).argmax(1).numpy() == labels).mean()


def data():
    return make_actions(2000, seed=1), make_actions(500, seed=2)


def _stem(settings):
    key = fingerprint(Path(__file__), Path(detscenes.__file__), sorted(settings.items()),
                      torch.__version__)
    return f"vrs-action-{settings['net']}-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    (x, y, _), (vx, vy, _) = data()
    x, y = torch.tensor(x), torch.tensor(y)
    torch.manual_seed(settings["seed"])
    model = NETS[settings["net"]]()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(settings["seed"])
    history = []
    for step in range(1, settings["steps"] + 1):
        i = torch.randint(0, len(x), (32,), generator=g)
        loss = F.cross_entropy(model(x[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            model.eval()
            history.append([step, loss.item(), float(accuracy(model, vx, vy))])
            model.train()
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "seconds": seconds}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(net="frame", steps=1500, seed=0):
    settings = {"net": net, "steps": steps, "seed": seed}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = NETS[net]()
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds = report["history"], report["seconds"]
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
