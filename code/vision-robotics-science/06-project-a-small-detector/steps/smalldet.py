"""The project's module: scenes drawn with slice knobs, ch. 2's one-stage detector rebuilt
with an optional finer grid, its cached training, and evaluation by slice with bootstrap
intervals. Chapter-local, not lab.

    KNOBS: each scene draws one value of each knob; slices(scene) -> its {knob: value}
    sliced(n, seed, weights=None) -> scenes, each with .slice; weights oversample cells
    trained(grid=8, oversample=None, seed=0, steps=10000) -> model in eval mode, .history
    detect(model, scenes) -> per scene (boxes, scores, labels)
    slice_ap(found, scenes, keep, threshold=0.5, boots=200, seed=0) -> mAP, (low, high)
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import detection, detscenes
from lab.detection import iou, mean_ap, nms
from lab.detscenes import images, make_scene
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

CLASSES = 4
KNOBS = {"size": {"small": (3.0, 5.0), "large": (6.0, 12.0)},
         "colour": {"grey": ("grey",), "colour": ("red", "green", "blue")},
         "background": {"plain": "plain", "texture": "texture"},
         "crowding": {"sparse": ((1, 2), 0.0), "crowded": ((4, 6), 0.3)}}
CELLS = list(itertools.product(*(list(v) for v in KNOBS.values())))   # 16 combinations


def sliced(n, seed, weights=None):
    """n scenes; scene i draws a cell (one value per knob) uniformly, or by weights."""
    rng = np.random.default_rng(seed)
    p = None if weights is None else np.array(weights, float) / np.sum(weights)
    out = []
    for i, c in enumerate(rng.choice(len(CELLS), n, p=p)):
        size, colour, back, crowd = CELLS[c]
        (lo, hi), overlap = KNOBS["crowding"][crowd]
        s = make_scene(seed * 1_000_003 + i, n_objects=(lo, hi), radii=KNOBS["size"][size],
                       colours=KNOBS["colour"][colour], background_kind=back,
                       max_overlap=overlap)
        s.slice = dict(zip(KNOBS, CELLS[c], strict=True))
        out.append(s)
    return out


def anchors(grid=8, sizes=(6.0, 10.0, 18.0)):
    stride = 64 / grid
    c = np.arange(stride / 2, 64, stride)
    cy, cx = np.meshgrid(c, c, indexing="ij")
    return np.stack([np.stack([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], -1)
                     for s in sizes], 2).reshape(-1, 4).astype(np.float32)


def assign(a, boxes, pos=0.5, neg=0.4):
    target = np.zeros(len(a), np.int64)
    if len(boxes) == 0:
        return target
    m = iou(a, boxes)
    top, which = m.max(1), m.argmax(1)
    target[top >= neg] = -1
    target[top >= pos] = which[top >= pos] + 1
    target[m.argmax(0)] = np.arange(len(boxes)) + 1         # each object: its best anchor
    return target


def encode(boxes, a):
    wa, ha = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    dx = (boxes[:, 0] + boxes[:, 2] - a[:, 0] - a[:, 2]) / 2 / wa
    dy = (boxes[:, 1] + boxes[:, 3] - a[:, 1] - a[:, 3]) / 2 / ha
    return np.stack([dx, dy, np.log(w / wa), np.log(h / ha)], 1)


def decode(d, a):
    wa, ha = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    cx = (a[:, 0] + a[:, 2]) / 2 + d[:, 0] * wa
    cy = (a[:, 1] + a[:, 3]) / 2 + d[:, 1] * ha
    w, h = wa * np.exp(d[:, 2]), ha * np.exp(d[:, 3])
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


class Detector(nn.Module):
    """Ch. 2's one-stage detector: strided convolutions to a grid of 8 x 8 (stride 8) or, with
    grid=16, one stride fewer (stride 4); per anchor, objectness, class logits, offsets."""

    def __init__(self, grid=8, n_anchors=3, w=16):
        super().__init__()
        strides = [2, 2, 2] if grid == 8 else [2, 2, 1]
        self.backbone = nn.Sequential(
            nn.Conv2d(3, w, 3, strides[0], 1), nn.ReLU(),
            nn.Conv2d(w, 2 * w, 3, strides[1], 1), nn.ReLU(),
            nn.Conv2d(2 * w, 2 * w, 3, strides[2], 1), nn.ReLU(),
            nn.Conv2d(2 * w, 2 * w, 3, 1, 1), nn.ReLU())
        self.head = nn.Conv2d(2 * w, n_anchors * (1 + CLASSES + 4), 1)
        self.grid, self.n_anchors = grid, n_anchors

    def forward(self, x):
        out = self.head(self.backbone(x)).view(len(x), self.n_anchors, 1 + CLASSES + 4,
                                               self.grid, self.grid)
        out = out.permute(0, 3, 4, 1, 2).reshape(len(x), -1, 1 + CLASSES + 4)
        return out[..., 0], out[..., 1:1 + CLASSES], out[..., 1 + CLASSES:]


def targets(scenes, a):
    classes = np.zeros((len(scenes), len(a)), np.int64)
    offsets = np.zeros((len(scenes), len(a), 4), np.float32)
    for k, s in enumerate(scenes):
        t = assign(a, s.boxes)
        pos = t > 0
        offsets[k][pos] = encode(s.boxes[t[pos] - 1], a[pos])
        classes[k] = np.where(pos, s.labels[np.maximum(t, 1) - 1] + 1, t)
    return torch.from_numpy(classes), torch.from_numpy(offsets)


def loss(model, x, classes, offsets):
    obj, logits, d = model(x)
    pos, used = classes > 0, classes >= 0
    n = pos.sum().clamp(min=1)
    l_obj = F.binary_cross_entropy_with_logits(obj, pos.float(), reduction="none")[used].sum()
    l_cls = F.cross_entropy(logits[pos], classes[pos] - 1, reduction="sum")
    l_box = F.smooth_l1_loss(d[pos], offsets[pos], beta=1 / 9, reduction="sum")
    return (l_obj + l_cls + l_box) / n


def detect(model, scenes, threshold=0.05, nms_at=0.5):
    a = anchors(model.grid)
    out = []
    for i in range(0, len(scenes), 256):
        with torch.no_grad():
            obj, logits, d = model(torch.as_tensor(images(scenes[i:i + 256])))
        score = (torch.sigmoid(obj)[..., None] * torch.softmax(logits, -1)).numpy()
        for s, dd in zip(score, d.numpy(), strict=True):
            best, label = s.max(1), s.argmax(1)
            k = best > threshold
            boxes, best, label = decode(dd[k], a[k]), best[k], label[k]
            keep = nms(boxes, best, nms_at)
            out.append((boxes[keep], best[keep], label[keep]))
    return out


def slice_ap(found, scenes, keep=None, threshold=0.5, boots=200, seed=0):
    """mAP over the scenes where keep(scene) holds, with a 95 % bootstrap interval."""
    idx = np.array([i for i, s in enumerate(scenes) if keep is None or keep(s)])
    preds = [found[i] for i in idx]
    gts = [(scenes[i].boxes, scenes[i].labels) for i in idx]
    value = mean_ap(preds, gts, CLASSES, threshold)[0]
    if boots == 0:
        return value, (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boots):
        j = rng.integers(0, len(idx), len(idx))
        sample = [preds[k] for k in j], [gts[k] for k in j]
        draws.append(mean_ap(*sample, CLASSES, threshold)[0])
    return value, tuple(np.percentile(draws, [2.5, 97.5]))


def test_set():
    return sliced(2000, seed=2)


def _stem(settings):
    key = fingerprint(Path(__file__), Path(detscenes.__file__), Path(detection.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-smalldet-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    weights = None
    if settings["oversample"]:                          # a cell, given as its four values
        weights = [3.0 if list(c) == settings["oversample"] else 1.0 for c in CELLS]
    train = sliced(20000, seed=1, weights=weights)
    a = anchors(settings["grid"])
    classes, offsets = targets(train, a)
    x = torch.empty((len(train), 3, 64, 64), dtype=torch.uint8)        # 246 MB as bytes
    for i in range(0, len(train), 1000):                # a chunk at a time, then let it go
        chunk = (images(train[i:i + 1000]) * 255).round().astype(np.uint8)
        x[i:i + 1000] = torch.from_numpy(chunk)
        train[i:i + 1000] = [None] * len(train[i:i + 1000])
    del train
    torch.manual_seed(settings["seed"])
    model = Detector(settings["grid"])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(settings["seed"])
    history = []
    for step in range(1, settings["steps"] + 1):
        i = torch.randint(0, len(x), (32,), generator=g)
        value = loss(model, x[i].float() / 255, classes[i], offsets[i])
        opt.zero_grad()
        value.backward()
        opt.step()
        if step % 2000 == 0:
            history.append([step, value.item()])
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "seconds": seconds}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(grid=8, oversample=None, seed=0, steps=10000):
    settings = {"grid": grid, "oversample": oversample and list(oversample), "seed": seed,
                "steps": steps}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = Detector(grid)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds = report["history"], report["seconds"]
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
