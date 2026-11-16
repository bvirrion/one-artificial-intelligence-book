"""Ch. 3's point-prompted segmenter: an image encoder run once, a point embedded as a token,
and a small decoder whose output tokens attend to the image and are read out as masks, with a
predicted IoU for each. Trained once, in a cached run. Chapter-local, not lab.

    sample(scenes, rng, group=0.0) -> images, points (n, 2), targets (n, 64, 64): the mask
        of the object under the point or, with probability group, it and its neighbours
    trained(outputs=1, group=0.0, steps=3000, seed=0) -> model in eval mode with .history
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import detscenes
from lab.detscenes import make_scenes
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from scipy import ndimage
from torch import nn

D = 32


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.ReLU())


def fourier(xy):
    """Positions in pixels (..., 2) -> sines and cosines at 8 frequencies (..., 32)."""
    a = (xy / 64)[..., None] * (2.0 ** torch.arange(8) * math.pi)
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class Prompted(nn.Module):
    def __init__(self, outputs=1):
        super().__init__()
        self.fine = block(3, 16)                                         # 64 x 64
        self.encoder = nn.Sequential(block(16, D, 2), block(D, D, 2), block(D, D))  # 16 x 16
        self.position = nn.Parameter(0.02 * torch.randn(256, D))
        self.point = nn.Linear(32, D)                                    # Fourier features in
        self.tokens = nn.Parameter(0.02 * torch.randn(outputs, D))       # one per mask out
        self.attend = nn.MultiheadAttention(D, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D))
        self.pixels = nn.Conv2d(D + 16 + 32, D, 1)                       # per-pixel features
        self.score = nn.Linear(D, 1)                                     # predicted IoU
        c = torch.arange(64) + 0.5                                       # pixel centres
        xy = torch.stack(torch.meshgrid(c, c, indexing="xy"), -1)
        self.register_buffer("where", fourier(xy).permute(2, 0, 1))      # (32, 64, 64)

    def forward(self, x, points):
        fine = self.fine(x)
        grid = self.encoder(fine)                                        # (n, D, 16, 16)
        image = grid.flatten(2).transpose(1, 2) + self.position          # (n, 256, D)
        q = self.tokens[None] + self.point(fourier(points))[:, None]     # (n, outputs, D)
        q = q + self.attend(q, image, image, need_weights=False)[0]
        q = q + self.mlp(q)
        up = F.interpolate(grid, scale_factor=4, mode="bilinear")
        where = self.where.expand(len(x), -1, -1, -1)
        pix = self.pixels(torch.cat([up, fine, where], 1))               # (n, D, 64, 64)
        masks = torch.einsum("nkd,ndhw->nkhw", q, pix) / math.sqrt(D)
        return masks, self.score(q)[..., 0]


def sample(scenes, rng, group=0.0):
    ims, points, targets = [], [], []
    for s in scenes:
        k = rng.integers(len(s.masks))
        ys, xs = np.nonzero(s.masks[k])
        j = rng.integers(len(ys))
        target = s.masks[k]
        if rng.random() < group:                    # the object and everything touching it
            grown = ndimage.binary_dilation(target, iterations=2)
            target = s.masks[[m.any() for m in s.masks & grown]].any(0)
        ims.append(s.image)
        points.append([xs[j] + 0.5, ys[j] + 0.5])
        targets.append(target)
    return (torch.tensor(np.stack(ims)), torch.tensor(points, dtype=torch.float32),
            torch.tensor(np.stack(targets), dtype=torch.float32))


def mask_iou(logits, target):
    p = logits > 0
    t = target > 0.5
    inter, union = (p & t).sum((-2, -1)), (p | t).sum((-2, -1))
    return inter / union.clamp(min=1)


def loss_fn(masks, scores, target):
    """Per output, BCE on every pixel; the loss of the best output only (all of them, if one);
    and the predicted IoU of every output against its true IoU."""
    bce = F.binary_cross_entropy_with_logits(masks, target[:, None].expand_as(masks),
                                             reduction="none").mean((-2, -1))  # (n, outputs)
    best = bce.min(1).values
    iou = mask_iou(masks.detach(), target[:, None])
    return best.mean() + F.mse_loss(scores, iou)


def data(n_train=2000, n_val=300):
    knobs = {"max_overlap": 0.5}
    return make_scenes(n_train, seed=11, **knobs), make_scenes(n_val, seed=12, **knobs)


def _stem(settings):
    key = fingerprint(Path(__file__), Path(detscenes.__file__), sorted(settings.items()),
                      torch.__version__)
    return f"vrs-prompted-{key}"


def evaluate(model, val, group, seed=0):
    x, p, t = sample(val, np.random.default_rng(seed), group)
    with torch.no_grad():
        masks, scores = model(x, p)
    pick = scores.argmax(1)
    chosen = masks[torch.arange(len(x)), pick]
    return mask_iou(chosen, t).mean().item()


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    train, val = data()
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    model = Prompted(settings["outputs"])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for step in range(1, settings["steps"] + 1):
        idx = rng.integers(0, len(train), 32)
        x, p, t = sample([train[i] for i in idx], rng, settings["group"])
        loss = loss_fn(*model(x, p), t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % settings["every"] == 0:
            model.eval()
            history.append([step, loss.item(), evaluate(model, val, settings["group"])])
            model.train()
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "seconds": seconds}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(outputs=1, group=0.0, steps=3000, seed=0, every=500):
    settings = {"outputs": outputs, "group": group, "steps": steps, "seed": seed,
                "every": every}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = Prompted(outputs)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds = report["history"], report["seconds"]
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
