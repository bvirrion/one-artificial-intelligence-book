"""A small convolutional network that finds widgets in a screenshot (helper of s04 to s10)."""
import random

import numpy as np
import torch
from lab.desktop import BANNER_MS, FIELDS, TARGETS, Desktop, inside
from torch import nn

WORDS = "Ana Ruiz notes plans Friday budget lunch draft report the soon".split()


def scene(seed, size=None):
    """A desktop in a random state: size, banner, dialog, typed text, focus, status."""
    r = random.Random(seed)
    d = Desktop(seed=seed, size=size or r.uniform(0.5, 1.3))
    d.banner_at = -BANNER_MS if r.random() < 0.3 else None
    for name in FIELDS:
        d.values[name] = " ".join(r.choices(WORDS, k=r.randint(0, 4)))
    d.focus, d.status = r.choice((*FIELDS, "Send", None)), r.choice(("", "", "Sent"))
    d.dialog_at = 0 if r.random() < 0.3 else None
    d.act({"action": "wait", "ms": 0})
    return d


def tensor(image):
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1)


def cells(image):
    """The centre of each output cell, in pixels of the image: cell j covers 4j to 4j + 3."""
    ys, xs = torch.meshgrid(torch.arange((image.height + 3) // 4) * 4 + 2.0,
                            torch.arange((image.width + 3) // 4) * 4 + 2.0, indexing="ij")
    return xs.flatten(), ys.flatten()


def labels(d, image, scale):
    """For each target, its odds spread evenly on the cells inside its box and outside the
    dialog, or all on the last place, 'absent'."""
    xs, ys = (c / scale for c in cells(image))
    w, out = d.widgets(), torch.zeros(len(TARGETS), len(xs) + 1)

    def on(box):
        return (xs >= box[0]) & (xs <= box[2]) & (ys >= box[1]) & (ys <= box[3])
    for k, name in enumerate(TARGETS):
        hit = on(w[name][1]) if name in w else torch.zeros(len(xs), dtype=torch.bool)
        if name != "OK" and "dialog" in w:
            hit &= ~on(w["dialog"][1])
        out[k, :-1], out[k, -1] = hit / max(1, hit.sum()), float(not hit.any())
    return out


class Grounder(nn.Module):
    """Four convolutions to a map at a quarter of the image's resolution, with a score per
    cell for each target, and one score for 'absent' from the whole image."""
    def __init__(self, width=16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=4, dilation=4), nn.ReLU())
        self.where = nn.Conv2d(width, len(TARGETS), 1)
        self.absent = nn.Linear(width, len(TARGETS))

    def forward(self, x):
        f = self.body(x)
        absent = self.absent(f.amax((2, 3)))[..., None]
        return torch.cat([self.where(f).flatten(2), absent], 2)


def train(scale, scenes=1024, steps=800, batch=8, seed=0):
    """A grounder for screenshots at this scale, trained on scenes no test uses."""
    torch.manual_seed(seed)
    ds = [scene(10_000 + i) for i in range(scenes)]
    shots = [d.screenshot(scale) for d in ds]
    x = torch.stack([tensor(s) for s in shots])
    y = torch.stack([labels(d, s, scale) for d, s in zip(ds, shots, strict=True)])
    net, g = Grounder(), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(steps):
        i = torch.randint(len(x), (batch,), generator=g)
        loss = -(y[i] * net(x[i]).log_softmax(-1)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def ground(net, image):
    """Where the network sees each target, in pixels of the image, or None: the mean of the
    cells within two of its best cell, weighted by their odds."""
    odds, (xs, ys), out = net(tensor(image)[None])[0].softmax(-1), cells(image), {}
    for k, name in enumerate(TARGETS):
        best = int(odds[k].argmax())
        p = odds[k, :-1] * (((xs - xs[best % len(xs)]).abs() <= 8)
                            & ((ys - ys[best % len(xs)]).abs() <= 8))
        out[name] = None if best == len(xs) else (float((p * xs).sum() / p.sum()),
                                                  float((p * ys).sum() / p.sum()))
    return out


def right(d, name, point, scale):
    """Did the network get it right: a point on the part of the widget no dialog covers, or
    None for a widget that is not on the screen?"""
    w = d.widgets()
    if name not in w or point is None:
        return name not in w and point is None
    x, y = point[0] / scale, point[1] / scale
    covered = name != "OK" and "dialog" in w and inside(w["dialog"][1], x, y)
    return inside(w[name][1], x, y) and not covered
